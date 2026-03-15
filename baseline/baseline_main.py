import os
from argparse import ArgumentParser


def parse_args():
    parser = ArgumentParser(description="Run GenRec baselines from inside DDBC/baseline.")
    parser.add_argument("--model", type=str, required=True,
                        help="Baseline model name, e.g. SASRec, TIGER, BundleNAT, BiLSTM")
    parser.add_argument("--dataset", type=str, required=True,
                        help="Dataset name, e.g. spotify, pog")
    parser.add_argument("--feature_type", type=str, required=True,
                        help="Feature type, e.g. clhe, description_feature")
    parser.add_argument("--seq_len", type=int, required=True,
                        help="Sequence length, e.g. 30")
    parser.add_argument("--mode", type=str, default="item",
                        help="Mode field passed to GenRec config (default: item)")
    parser.add_argument("--config_file", type=str, nargs="*", default=None,
                        help="Extra yaml config file(s) to load. "
                             "Paths can be absolute, or relative to DDBC/baseline.")
    # Forward any extra args to GenRec-style parse_command_line_args.
    args, remaining = parser.parse_known_args()
    return args, remaining


def main():
    # Use the local baseline.genrec package.
    from .genrec.pipeline import Pipeline
    from .genrec.utils import get_config, parse_command_line_args

    base_args, remaining = parse_args()

    # Convert extra CLI args into config_dict overrides.
    extra_config = parse_command_line_args(remaining) if remaining else {}

    # Resolve config_file paths; relative paths are based on DDBC/baseline.
    config_files = base_args.config_file
    if config_files:
        ddbc_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        baseline_root = os.path.join(ddbc_root, "baseline")
        normalized = []
        for p in config_files:
            if not os.path.isabs(p):
                normalized.append(os.path.join(baseline_root, p))
            else:
                normalized.append(p)
        config_files = normalized

    # Build config via get_config first.
    config = get_config(
        model_name=base_args.model,
        dataset_name=base_args.dataset,
        feature_type=base_args.feature_type,
        mode=base_args.mode,
        seq_len=base_args.seq_len,
        config_file=config_files,
        config_dict=extra_config,
    )

    # Prefix run_id to distinguish baseline runs inside DDBC.
    config["run_id"] = f"ddbc_baseline_{config.get('run_id', 'genrec_default')}"

    # Initialize Pipeline with the resolved config_dict.
    pipe = Pipeline(
        model_name=base_args.model,
        dataset_name=base_args.dataset,
        feature_type=base_args.feature_type,
        mode=base_args.mode,
        seq_len=base_args.seq_len,
        tokenizer=None,
        trainer=None,
        config_dict=config,
        config_file=None,
    )
    pipe.run()


if __name__ == "__main__":
    main()

