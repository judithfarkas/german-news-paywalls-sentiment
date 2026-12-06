"""Run the fixed three-epoch headline/abstract reproducibility experiments.

Run from the repository root, after preparing ignored data/private/rerun CSVs.
No test results are consulted for hyperparameters, checkpoint selection, or plots.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
import platform
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from news_thesis.training import TrainingConfig, train_bert

REVISION = "0b061b4f7ce140d10dce6b6bd8a77da8ec80931b"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=ROOT / "data/private/rerun")
    parser.add_argument("--cache", type=Path, required=True, help="Hugging Face cache containing the pinned base checkpoint")
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    parser.add_argument("--download-base", action="store_true", help="Download only the pinned public base model into --cache")
    parser.add_argument("--experiments", type=Path, default=ROOT / "experiments/rerun_2026")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "results/rerun_2026")
    args = parser.parse_args()
    import torch
    if args.download_base:
        from huggingface_hub import snapshot_download
        snapshot_download("google-bert/bert-base-german-cased", revision=REVISION,
            allow_patterns=["config.json", "vocab.txt", "tokenizer_config.json", "tokenizer.json", "model.safetensors"],
            cache_dir=str(args.cache), token=False)
    torch.set_num_threads(4)
    output, checkpoints = args.experiments, args.checkpoints
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose a new experiment directory; completed evidence is never overwritten.")
    if checkpoints.exists() and any(checkpoints.iterdir()):
        raise FileExistsError("Choose a new checkpoint directory.")
    output.mkdir(parents=True, exist_ok=True)
    config = TrainingConfig(model_name="google-bert/bert-base-german-cased", revision=REVISION,
        epochs=3, batch_size=8, learning_rate=4e-5, max_length=512, seed=42,
        device=args.device, local_files_only=True, dynamic_padding=True,
        evaluate_training=True, log_initial_metrics=True)
    split_manifest = json.loads((args.splits / "split_manifest.json").read_text())
    protocol = {
        "purpose": "2026 reproducibility rerun; not a new independent blind benchmark.",
        "model_card": "https://huggingface.co/google-bert/bert-base-german-cased",
        "config": asdict(config), "optimizer": {"name": "AdamW", "weight_decay": .01,
            "betas": [.9, .999], "eps": 1e-8},
        "lr_schedule": "Constant learning rate; historical baseline, not the five-epoch scheduled experiment.",
        "selection": "Three epochs fixed before training. Final epoch retained regardless of validation results.",
        "replicates": "One seed per task. No cross-seed uncertainty estimates or confidence bands.",
        "curves": "Epochs 0 through 3; training and validation cross-entropy evaluated in eval mode at identical checkpoints.",
        "test_policy": "Historical 447-article test set evaluated once per task after fixed training. It was reused during the thesis and is not pristine.",
        "split_manifest": split_manifest,
        "runtime_note": "Python 3.11/PyTorch 2.8.0 on Apple MPS differs from the thesis-era runtime. This is a documented rerun, not an exact reconstruction of historical scores.",
        "implementation_changes": "Dynamic within-batch padding preserves untruncated tokens up to 512 and records the setting. Seeding and split integrity checks are refactoring safeguards.",
    }
    protocol["training_source_sha256"] = hashlib.sha256((ROOT / "src/news_thesis/training.py").read_bytes()).hexdigest()
    protocol["splitting_source_sha256"] = hashlib.sha256((ROOT / "src/news_thesis/splitting.py").read_bytes()).hexdigest()
    protocol["environment_lock_sha256"] = hashlib.sha256((ROOT / "requirements-rerun.lock").read_bytes()).hexdigest()
    weight_path = args.cache / ("models--google-bert--bert-base-german-cased/snapshots/" + REVISION) / "model.safetensors"
    protocol["pretrained_weights_sha256"] = hashlib.sha256(weight_path.read_bytes()).hexdigest()
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    for folder, stem, text, label in [("headline", "headlines", "Headline", "Headline Score"),
                                      ("abstract", "abstracts", "Abstract", "Abstract Score")]:
        print("STARTING " + folder, flush=True)
        result = train_bert(args.splits / (stem + "_train.csv"), checkpoints / folder, text, label,
            validation_csv=args.splits / (stem + "_val.csv"), test_csv=args.splits / (stem + "_test.csv"),
            config=config, cache_dir=str(args.cache))
        result["python_version"] = platform.python_version()
        result["training_source_sha256"] = protocol["training_source_sha256"]
        (checkpoints / folder / "experiment.json").write_text(json.dumps(result, indent=2) + "\n")
        public = output / folder
        public.mkdir(parents=True, exist_ok=True)
        (public / "experiment.json").write_text(json.dumps(result, indent=2) + "\n")
        print("COMPLETED " + folder, flush=True)
        del result
        if args.device == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
