import os
import numpy as np

import fsspec
import hydra
import lightning as L
import omegaconf
import rich.syntax
import rich.tree
import torch

import time
from tqdm import tqdm

import dataloader
import diffusion
from evaluator import Evaluator
import utils
from collections import defaultdict, OrderedDict
from dataset import AbstractDataset
# from tokenize.utils import get_dataset
from torch.utils.data import DataLoader
import json

from safetensors.torch import load_file
import warnings
warnings.filterwarnings("ignore")

torch.cuda.empty_cache()


omegaconf.OmegaConf.register_new_resolver(
  'cwd', os.getcwd)
omegaconf.OmegaConf.register_new_resolver(
  'device_count', torch.cuda.device_count)
omegaconf.OmegaConf.register_new_resolver(
  'eval', eval)
omegaconf.OmegaConf.register_new_resolver(
  'div_up', lambda x, y: (x + y - 1) // y)


def _load_from_checkpoint(config, tokenizer):
  if 'hf' in config.backbone:
    return diffusion.Diffusion(
      config, tokenizer=tokenizer).to('cuda')
  
  return diffusion.Diffusion.load_from_checkpoint(
    config.eval.checkpoint_path,
    tokenizer=tokenizer,
    config=config)


@L.pytorch.utilities.rank_zero_only
def _print_batch(train_ds, valid_ds, tokenizer, k=64):
  for dl_type, dl in [
    ('train', train_ds), ('valid', valid_ds)]:
    print(f'Printing {dl_type} dataloader batch.')

    batch = next(iter(dl))
    first = batch['input_ids'][0, :k]
    last = batch['input_ids'][0, -k:]
    print('ids:', first)
    print('ids:', last)


    # An example when "rq_codebook_size == 128, rq_n_codebooks == 3":
    #     0: bos
    #     1-128: digit 1
    #     129-256: digit 2
    #     257-384: digit 3
    #     385-512: digit 4(aviod conflict)
    #     513: boi
    #     514: eos




def generate_samples(config, logger, tokenizer, tokenized_datasets):
  logger.info('Generating samples.')
  model = _load_from_checkpoint(config=config,
                                tokenizer=tokenizer)
  model.gen_ppl_metric.reset()
  if config.eval.disable_ema:
    logger.info('Disabling EMA.')
    model.ema = None
  stride_length = config.sampling.stride_length
  num_strides = config.sampling.num_strides
  for _ in range(config.sampling.num_sample_batches):
    if config.sampling.semi_ar:
      _, intermediate_samples, _ = model.restore_model_and_semi_ar_sample(
        stride_length=stride_length,
        num_strides=num_strides,
        dt=1 / config.sampling.steps)
      text_samples = intermediate_samples[-1]
      # Note: Samples generated using semi-ar method
      # need to to be processed before computing generative perplexity
      # since these samples contain numerous <|endoftext|> tokens
      # and diffusion.compute_generative_perplexity() discards
      # any text after the first EOS token.
    else:
      samples = model.restore_model_and_sample(
        num_steps=config.sampling.steps)
      text_samples = model.tokenizer.batch_decode(samples)
      model.compute_generative_perplexity(text_samples)
  print('Text samples:', text_samples)
  if not config.sampling.semi_ar:
    print('Generative perplexity:',
          model.gen_ppl_metric.compute())
  return text_samples

def _rec_eval(config, logger, tokenizer, tokenized_dataset):

  logger.info('Starting RecSys Evaluation.')

  model = _load_from_checkpoint(config=config, tokenizer=tokenizer)
  evaluator = Evaluator(config['evaluator'], tokenizer)

  if config.eval.disable_ema:
      logger.info('Disabling EMA.')
      model.ema = None

  wandb_logger = None
  if config.get('wandb', None) is not None:
      wandb_logger = L.pytorch.loggers.WandbLogger(
          config=omegaconf.OmegaConf.to_object(config),
          **config.wandb)

  test_ds = DataLoader(
      tokenized_dataset['test'],
      batch_size=config['eval_batch_size'], 
      shuffle=False,
      collate_fn=tokenizer.collate_fn['test']
  )

  model.eval()
  all_results = defaultdict(list)
      
  with torch.no_grad():
    for batch in tqdm(test_ds, desc="Evaluating", ncols=100):  
      input_ids = batch['input_ids']
      labels = batch.get('labels')

      stride_length = input_ids.shape[1] #Only work for input length = output length
      num_strides = 1
      max_k = max(config['evaluator']['topk'])
      text_samples = torch.zeros((input_ids.shape[0], max_k, stride_length*num_strides), dtype=torch.long) 

      for i in range(max_k):
        _, intermediate_samples, _ = model.restore_model_and_semi_ar_sample(
            input_ids=input_ids,
            stride_length=stride_length,
            num_strides=num_strides,
            dt=1 / config.sampling.steps
        )

        gen_seq = torch.tensor(intermediate_samples[-1])
        
        text_samples[:, i, :] = gen_seq
        
      result = evaluator.calculate_metrics(text_samples, labels)
      for key, value in result.items():
          all_results[key].append(value)
            
  output_results = OrderedDict()
  
  for key, values in all_results.items():
    if isinstance(values, list):  
        vals = []
        for v in values:
            if torch.is_tensor(v):
                if v.numel() == 1:  
                    vals.append(v.item())
                else:  
                    vals.extend(v.detach().cpu().numpy().tolist())
            else:
                vals.append(float(v))
        mean_val = float(torch.tensor(vals).mean().item())
        output_results[key] = round(mean_val, 4)  

    elif torch.is_tensor(values):
        if values.numel() == 1:
            output_results[key] = round(values.item(), 4)
        else:
            output_results[key] = round(values.detach().cpu().numpy().mean().item(), 4)

    else:
        output_results[key] = round(float(values), 4)

  print("output_results", output_results)
  return output_results

def _ppl_eval(config, logger, tokenizer, tokenized_dataset):
  logger.info('Starting Zero Shot Eval.')

  model = _load_from_checkpoint(config=config,
                                tokenizer=tokenizer)
  if config.eval.disable_ema:
    logger.info('Disabling EMA.')
    model.ema = None

  wandb_logger = None
  if config.get('wandb', None) is not None:
    wandb_logger = L.pytorch.loggers.WandbLogger(
      config=omegaconf.OmegaConf.to_object(config),
      ** config.wandb)
  callbacks = []
  if 'callbacks' in config:
    for _, callback in config.callbacks.items():
      callbacks.append(hydra.utils.instantiate(callback))

  trainer = hydra.utils.instantiate(
    config.trainer,
    default_root_dir=os.getcwd(),
    callbacks=callbacks,
    strategy=hydra.utils.instantiate(config.strategy),
    logger=wandb_logger)
  
  test_ds = DataLoader(
    tokenized_dataset['test'],
    batch_size=config['eval_batch_size'],
    shuffle=False,
    collate_fn=tokenizer.collate_fn['test'])
  # _, valid_ds = dataloader.get_dataloaders(
  #   config, tokenizer, skip_train=True, valid_seed=config.seed)
  trainer.validate(model, test_ds) #valid_ds


def _train(config, logger, tokenizer, tokenized_dataset, trainer=None):
  logger.info('Starting Training.')
  wandb_logger = None
  if config.get('wandb', None) is not None:
    wandb_logger = L.pytorch.loggers.WandbLogger(
      config=omegaconf.OmegaConf.to_object(config),
      ** config.wandb)

  if (config.checkpointing.resume_from_ckpt
      and config.checkpointing.resume_ckpt_path is not None
      and utils.fsspec_exists(
        config.checkpointing.resume_ckpt_path)):
    ckpt_path = config.checkpointing.resume_ckpt_path
  else:
    ckpt_path = None

  # Lightning callbacks
  callbacks = []
  if 'callbacks' in config:
    for _, callback in config.callbacks.items():
      callbacks.append(hydra.utils.instantiate(callback))
  # print(callbacks)
  # DataLoader
  train_ds = DataLoader(
      tokenized_dataset['train'],
      batch_size=config['train_batch_size'],
      shuffle=True,
      collate_fn=tokenizer.collate_fn['train']
  )
  valid_ds = DataLoader(
      tokenized_dataset['valid'],
      batch_size=config['eval_batch_size'],
      shuffle=False,
      collate_fn=tokenizer.collate_fn['val']
  )

  # train_ds, valid_ds = dataloader.get_dataloaders(
    # config, tokenizer)
  # _print_batch(train_ds, valid_ds, tokenizer)
  # model = _load_from_checkpoint(config, tokenizer)
  model = diffusion.Diffusion(
    config, tokenizer) # tokenizer=valid_ds

  # model.load_state_dict(
  #   load_file(ckpt_path),strict=False)
  
  trainer = hydra.utils.instantiate(
    config.trainer,
    default_root_dir=os.getcwd(),
    callbacks=callbacks,
    strategy=hydra.utils.instantiate(config.strategy),
    logger=wandb_logger)
  
  trainer.fit(model, train_ds, valid_ds)
  # Trainer
  # if trainer is not None:
  #   trainer = trainer
  # else:
  #   trainer = get_trainer("MDLM")(config, model, tokenizer) #
  # trainer.fit(train_dataloader, val_dataloader)
    



@hydra.main(version_base=None, config_path='configs',
            config_name='config')
def main(config):
  """Main entry point for training."""
  L.seed_everything(config.seed)
  
  logger = utils.get_logger(__name__)
  # Dataset
  dataset = AbstractDataset(config)
  split_datasets = dataset.split()

  # Tokenizer
  tokenizer = dataloader.get_tokenizer(config,dataset)
  # if config['cir'] == 'none': #do not use rqvae
  #   tokenized_datasets = tokenizer.raw_tokenize(split_datasets)
    
  # elif config['cir'] == 1: # do not transfer items to components
  tokenized_datasets = tokenizer.tokenize(split_datasets) 
  # else: # 3 5 10 15 or other number
    # tokenized_datasets = tokenizer.transfor_tokenzie(split_datasets) # spotify: transfer items sequence to component sequence

  if config.mode == 'sample_eval':
    generate_samples(config, logger, tokenizer, tokenized_datasets)
  elif config.mode == 'ppl_eval':
    _ppl_eval(config, logger, tokenizer, tokenized_datasets)
  elif config.mode == 'rec_eval':
    _rec_eval(config, logger, tokenizer, tokenized_datasets)
  else:
    _train(config, logger, tokenizer,tokenized_datasets)


if __name__ == '__main__':
  main()


