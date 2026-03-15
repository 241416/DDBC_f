import importlib
import os
import re
import sys
import yaml
import html
import hashlib
import datetime
import requests
from typing import Union, Optional
import logging
from logging import getLogger

from .model import AbstractModel
from dataset import AbstractDataset
from accelerate.utils import set_seed


def init_seed(seed, reproducibility):
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)
    if reproducibility:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False


def get_local_time():
    cur = datetime.datetime.now()
    cur = cur.strftime("%b-%d-%Y_%H-%M-%S")
    return cur


def get_command_line_args_str():
    return '_'.join(sys.argv).replace('/', '|')


def get_file_name(config: dict, suffix: str = ''):
    config_str = "".join([str(value) for key, value in config.items() if key != 'accelerator'])
    md5 = hashlib.md5(config_str.encode(encoding="utf-8")).hexdigest()[:6]
    command_line_args = get_command_line_args_str()
    logfilename = "{}-{}-{}-{}{}".format(
        config["run_id"], command_line_args, config['run_local_time'], md5, suffix
    )
    return logfilename


def init_logger(config: dict):
    LOGROOT = config['log_dir']
    os.makedirs(LOGROOT, exist_ok=True)
    dataset_name = os.path.join(LOGROOT, config["dataset"])
    os.makedirs(dataset_name, exist_ok=True)
    model_name = os.path.join(dataset_name, config["model"])
    os.makedirs(model_name, exist_ok=True)

    logfilename = get_file_name(config, suffix='.log')
    logfilepath = os.path.join(LOGROOT, config["dataset"], config["model"], logfilename)

    filefmt = "%(asctime)-15s %(levelname)s  %(message)s"
    filedatefmt = "%a %d %b %Y %H:%M:%S"
    fileformatter = logging.Formatter(filefmt, filedatefmt)

    fh = logging.FileHandler(logfilepath)
    fh.setLevel(logging.INFO)
    fh.setFormatter(fileformatter)

    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)

    logging.basicConfig(level=logging.INFO, handlers=[sh, fh])


def log(message, logger, level: str = 'info'):
    if level == 'info':
        logger.info(message)
    elif level == 'error':
        logger.error(message)
    elif level == 'warning':
        logger.warning(message)
    elif level == 'debug':
        logger.debug(message)
    else:
        raise ValueError(f'Invalid log level: {level}')


def get_tokenizer(model_name: str):
    try:
        tokenizer_class = getattr(
            importlib.import_module(f'baseline.genrec.models.{model_name}.tokenizer'),
            f'{model_name}Tokenizer'
        )
    except Exception as e:
        raise ValueError(f'Tokenizer for model "{model_name}" not found. Error: {e}')
    return tokenizer_class


def get_model(model_name: Union[str, AbstractModel]) -> AbstractModel:
    if isinstance(model_name, AbstractModel):
        return model_name

    try:
        model_class = getattr(
            importlib.import_module('baseline.genrec.models'),
            model_name
        )
    except Exception as e:
        raise ValueError(f'Model "{model_name}" not found. Error: {e}')
    return model_class


def get_dataset() -> AbstractDataset:
    try:
        module_name = 'dataset'
        dataset_class = getattr(
            importlib.import_module(module_name),
            'AbstractDataset'
        )
    except Exception as e:
        print(f"Error: {e}")
        raise ValueError(f'AbstractDataset not found.')

    return dataset_class


def get_trainer(model_name: Union[str, AbstractModel]):
    from .trainer import Trainer
    if isinstance(model_name, str):
        try:
            trainer_class = getattr(
                importlib.import_module(f'baseline.genrec.models.{model_name}.trainer'),
                f'{model_name}Trainer'
            )
            return trainer_class
        except:
            return Trainer
    else:
        return Trainer


def get_total_steps(config, train_dataloader):
    if config['steps'] is not None:
        return config['steps']
    else:
        return len(train_dataloader) * config['epochs']


def convert_config_dict(config: dict) -> dict:
    for key in config:
        v = config[key]
        if not isinstance(v, str):
            continue
        try:
            new_v = eval(v)
            if new_v is not None and not isinstance(
                new_v, (str, int, float, bool, list, dict, tuple)
            ):
                new_v = v
        except (NameError, SyntaxError, TypeError):
            if isinstance(v, str) and v.lower() in ['true', 'false']:
                new_v = (v.lower() == 'true')
            else:
                new_v = v
        config[key] = new_v
    return config


def get_config(
    model_name: Union[str, AbstractModel],
    dataset_name: Union[str, AbstractDataset],
    feature_type: str,
    mode: str,
    seq_len: int,
    config_file: Union[str, list[str], None],
    config_dict: Optional[dict]
) -> dict:
    final_config = {}
    logger = getLogger()

    current_path = os.path.dirname(os.path.realpath(__file__))
    config_file_list = [os.path.join(current_path, 'default.yaml')]

    logger.info(
        'Custom dataset, '
        'whose config should be manually loaded and passed '
        'via "config_file" or "config_dict".'
    )
    final_config['dataset'] = dataset_name

    if isinstance(model_name, str):
        config_file_list.append(
            os.path.join(current_path, f'models/{model_name}/config.yaml')
        )
        final_config['model'] = model_name
    else:
        logger.info(
            'Custom model, '
            'whose config should be manually loaded and passed '
            'via "config_file" or "config_dict".'
        )
        final_config['model'] = model_name.__class__.__name__
    final_config['feature_type'] = feature_type
    final_config['mode'] = mode
    final_config['seq_len'] = seq_len

    if config_file:
        if isinstance(config_file, str):
            config_file = [config_file]
        config_file_list.extend(config_file)
    for file in config_file_list:
        cur_config = yaml.safe_load(open(file, 'r'))
        if cur_config is not None:
            final_config.update(cur_config)

    if config_dict:
        final_config.update(config_dict)

    final_config['run_local_time'] = get_local_time()

    final_config = convert_config_dict(final_config)

    return final_config


def parse_command_line_args(unparsed: list[str]) -> dict:
    args = {}
    for text_arg in unparsed:
        if '=' not in text_arg:
            raise ValueError(f"Invalid command line argument: {text_arg}, please add '=' to separate key and value.")
        key, value = text_arg.split('=')
        key = key[len('--'):]
        try:
            value = eval(value)
        except:
            pass
        args[key] = value
    return args


def list_to_str(l: Union[list, str]) -> str:
    if isinstance(l, list):
        return list_to_str(', '.join(l))
    else:
        return l


def clean_text(raw_text: str) -> str:
    text = list_to_str(raw_text)
    text = html.unescape(text)
    text = text.strip()
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'[\n\t]', ' ', text)
    text = re.sub(r' +', ' ', text)
    text = re.sub(r'[^\x00-\x7F]', ' ', text)
    return text


def init_device():
    import torch
    use_ddp = True if os.environ.get("WORLD_SIZE") else False
    if torch.cuda.is_available():
        return torch.device('cuda'), use_ddp
    else:
        return torch.device('cpu'), use_ddp


def config_for_log(config: dict) -> dict:
    import torch
    config = config.copy()
    config.pop('device', None)

    for k, v in config.items():
        if isinstance(v, (int, float, str, bool)):
            continue
        elif v is None:
            config[k] = "None"
        elif isinstance(v, torch.Tensor):
            config[k] = v.item() if v.numel() == 1 else str(v.tolist())
        elif isinstance(v, (list, dict, tuple, set)):
            config[k] = str(v)
        else:
            config[k] = str(v)
    return config

