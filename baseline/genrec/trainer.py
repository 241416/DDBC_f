import os
from tqdm import tqdm
import numpy as np
from collections import defaultdict, OrderedDict
from logging import getLogger
import torch

from torch.optim import AdamW
from torch.nn.utils import clip_grad_norm_
from transformers.optimization import get_scheduler

from .model import AbstractModel
from .tokenizer import AbstractTokenizer
from evaluator import Evaluator
from .utils import get_file_name, get_total_steps, config_for_log, log

import math


class Trainer:
    def __init__(self, config: dict, model: AbstractModel, tokenizer: AbstractTokenizer):
        self.config = config
        self.model = model
        self.accelerator = config['accelerator']
        self.evaluator = Evaluator(config, tokenizer)
        self.logger = getLogger()

        self.saved_model_ckpt = os.path.join(
            self.config['ckpt_dir'],
            get_file_name(self.config, suffix='.pth')
        )
        os.makedirs(os.path.dirname(self.saved_model_ckpt), exist_ok=True)

    def fit(self, train_dataloader, val_dataloader):
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.config['lr'],
            weight_decay=self.config['weight_decay']
        )

        total_n_steps = get_total_steps(self.config, train_dataloader)
        if total_n_steps == 0:
            self.log('No training steps needed.')
            return

        scheduler = get_scheduler(
            name="cosine",
            optimizer=optimizer,
            num_warmup_steps=self.config['warmup_steps'],
            num_training_steps=total_n_steps,
        )

        self.model, optimizer, train_dataloader, val_dataloader, scheduler = self.accelerator.prepare(
            self.model, optimizer, train_dataloader, val_dataloader, scheduler
        )
        cfg = config_for_log(self.config)
        for k, v in cfg.items():
            if not isinstance(v, (int, float, str, bool, torch.Tensor)):
                print(f"[WARN] {k}: {type(v)}, value={v}")

        self.accelerator.init_trackers(
            project_name=get_file_name(self.config, suffix=''),
            config=config_for_log(self.config),
            init_kwargs={"tensorboard": {"flush_secs": 60}},
        )

        n_epochs = np.ceil(total_n_steps / (len(train_dataloader) * self.accelerator.num_processes)).astype(int)
        best_epoch = 0
        best_val_score = -20

        for epoch in range(n_epochs):
            self.model.train()
            total_loss = 0.0
            train_progress_bar = tqdm(
                train_dataloader,
                total=len(train_dataloader),
                desc=f"Training - [Epoch {epoch + 1}]",
            )
            for batch in train_progress_bar:
                optimizer.zero_grad()
                outputs = self.model(batch)
                loss = outputs.loss
                self.accelerator.backward(loss)
                if self.config['max_grad_norm'] is not None:
                    clip_grad_norm_(self.model.parameters(), self.config['max_grad_norm'])
                optimizer.step()
                scheduler.step()
                total_loss = total_loss + loss.item()

            self.accelerator.log({"Loss/train_loss": total_loss / len(train_dataloader)}, step=epoch + 1)
            self.log(f'[Epoch {epoch + 1}] Train Loss: {total_loss / len(train_dataloader)}')

            if (epoch + 1) % self.config['eval_interval'] == 0:
                all_results = self.new_evaluate(val_dataloader)
                if self.accelerator.is_main_process:
                    for key in all_results:
                        self.accelerator.log({f"Val_Metric/{key}": all_results[key]}, step=epoch + 1)
                    self.log(f'[Epoch {epoch + 1}] Val Results: {all_results}')
                val_score = -all_results["nll"]
                if val_score > best_val_score:
                    best_val_score = val_score
                    best_epoch = epoch + 1
                    if self.accelerator.is_main_process:
                        if self.config['use_ddp']:
                            unwrapped_model = self.accelerator.unwrap_model(self.model)
                            torch.save(unwrapped_model.state_dict(), self.saved_model_ckpt)
                        else:
                            torch.save(self.model.state_dict(), self.saved_model_ckpt)
                        self.log(f'[Epoch {epoch + 1}] Saved model checkpoint to {self.saved_model_ckpt}')

        self.log(f'Best epoch: {best_epoch}, Best val score: {best_val_score}')

    def new_evaluate(self, dataloader):
        self.model.eval()

        total_loss = 0.0
        n_batches = 0

        val_progress_bar = tqdm(
            dataloader,
            total=len(dataloader),
            desc=f"Eval - val",
        )
        for batch in val_progress_bar:
            with torch.no_grad():
                batch = {k: v.to(self.accelerator.device) for k, v in batch.items()}
                outputs = self.model(batch)
                loss = outputs.loss
                total_loss += loss.item()
                n_batches += 1
        avg_loss = total_loss / n_batches
        perplexity = math.exp(avg_loss) if avg_loss < 20 else float("inf")

        output_results = OrderedDict()
        output_results["nll"] = round(avg_loss, 4)
        output_results["ppl"] = round(perplexity, 4)

        return output_results

    def evaluate(self, dataloader, split='test'):
        self.model.eval()
        all_results = defaultdict(list)
        val_progress_bar = tqdm(dataloader, total=len(dataloader), desc=f"Eval - {split}")
        try:
            for batch in val_progress_bar:
                batch = {k: v.to(self.accelerator.device) for k, v in batch.items()}
                preds = self.model.generate(batch, n_return_sequences=1)
                results = self.evaluator.calculate_metrics(preds, batch['labels'])
                for key, value in results.items():
                    all_results[key].append(value)
        except Exception as e:
            # Some baseline outputs may not match DDBC evaluator expectations.
            # Fallback to NLL/PPL to avoid interrupting the full training flow.
            self.log(f'[Eval fallback] Metric evaluation failed: {e}', level='warning')
            return self.new_evaluate(dataloader)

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

        return output_results

    def end(self):
        pass

    def log(self, message, level='info'):
        return log(message, self.logger, level=level)

