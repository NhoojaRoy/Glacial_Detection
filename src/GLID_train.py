# #### Imports and experiment settings.
import argparse
import hashlib
import json
from pathlib import Path as p
import random
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from scripts.GLID_data_builder import GLIDDataset
from src.checkpoint import restore_checkpoint, save_checkpoint
from src.engine import train_one_epoch, validate_one_epoch
from src.folds import assign_folds
from src.history import METRICS, plot_history, record_epoch, summarize_folds
from src.lake_model import ENCODERS, LakeSegmenter

ROOT = p(__file__).resolve().parents[1]
TRAIN_MANIFEST = ROOT / "manifests/train.pkl"
VALID_MANIFEST = ROOT / "manifests/valid.pkl"


# #### Batch-size-10 experiment: preserve earlier checkpoint directories.
RUN_DIR = ROOT / "checkpoints/cv4_batch10"
MODE = "cross_validation"  # Or "holdout"; use a distinct RUN_DIR for each experiment.

N_FOLDS = 4
EPOCHS = 90
RESUME = True
THRESHOLD = 0.5
SEED = 45
ETTA = 1e-4

# #### Require GPU training; stop rather than silently falling back to CPU.
DEVICE = "cuda"
BATCH = 4
CPU_THREADS = 2
NUM_WORKERS = 2


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_params(cpu_threads, device="auto"):
    if type(cpu_threads) is not int or cpu_threads < 1:
        raise ValueError("Enter a positive integer CPU thread count")
    if device not in ("auto", "cuda", "cpu"):
        raise ValueError(f"Device not recognized: {device}")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but no GPU is accessible")
    torch.set_num_threads(cpu_threads)
    selected = torch.device(device)
    print(f"Device: {selected} | CPU threads: {cpu_threads}", flush=True)
    # #### Report the GPU visible to this process, not just the requested setting.
    if selected.type == "cuda":
        properties = torch.cuda.get_device_properties(selected)
        print(
            f"GPU: {properties.name} | Total GPU memory: "
            f"{properties.total_memory / 1024**3:.2f} GiB",
            flush=True,
        )
    return selected


def set_data_param(num_workers, batch_size):
    if type(num_workers) is not int or num_workers < 0:
        raise ValueError("num_workers must be a nonnegative integer")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    return {"num_workers": num_workers, "batch_size": batch_size}


def build_loaders(train_dataset, valid_dataset, loader_params):
    return (
        DataLoader(train_dataset, shuffle=True, **loader_params),
        DataLoader(valid_dataset, shuffle=False, **loader_params),
    )

def pre_set(train_manifest, valid_manifest, device):
    train_dataset = GLIDDataset(train_manifest)
    valid_dataset = GLIDDataset(valid_manifest)
    if not len(train_dataset) or not len(valid_dataset):
        raise ValueError("Training and validation datasets must not be empty")
    loaders = build_loaders(
        train_dataset, valid_dataset, set_data_param(NUM_WORKERS, BATCH)
    )
    print(f"Training samples: {len(train_dataset)} | Validation samples: {len(valid_dataset)}", flush=True)
    print(
        f"Batch size: {BATCH} | Training batches: {len(loaders[0])} | "
        f"Validation batches: {len(loaders[1])}",
        flush=True,
    )
    return {"device": device, "train_loader": loaders[0], "valid_loader": loaders[1]}


def build_model(device, pretrained=True, encoder="resnet18"):
    model = LakeSegmenter(pretrained=pretrained, encoder=encoder).to(device)
    print(f"Model parameters: {sum(x.numel() for x in model.parameters()):,}", flush=True)
    return model


def build_train_tools(model):
    return torch.nn.BCEWithLogitsLoss(), torch.optim.Adam(model.parameters(), lr=ETTA)


# #### Epoch coordination, resumable history, and separate best/latest checkpoints.
def run_training(setup, model, criterion, optimizer, output_dir, resume=False):
    latest = output_dir / "latest.pt"
    start_epoch, best_iou = 1, float("-inf")
    if resume and latest.exists():
        start_epoch, best_iou = restore_checkpoint(latest, model, optimizer)
        if EPOCHS < start_epoch - 1:
            raise ValueError("EPOCHS is below the checkpoint's completed epoch")
        history_path = output_dir / "history.csv"
        if history_path.exists():
            history = pd.read_csv(history_path)
            history.loc[history["epoch"] < start_epoch].to_csv(history_path, index=False)
    for epoch in range(start_epoch, EPOCHS + 1):
        started = perf_counter()
        print(f"\n{output_dir.name} | Epoch {epoch}/{EPOCHS}", flush=True)
        train_results = train_one_epoch(
            model, setup["train_loader"], criterion, optimizer, setup["device"], THRESHOLD
        )
        valid_results = validate_one_epoch(
            model, setup["valid_loader"], criterion, setup["device"], THRESHOLD
        )
        seconds = perf_counter() - started
        for name, results in (("Training", train_results), ("Validation", valid_results)):
            print(name + " | " + " | ".join(
                f"{key}: {results[key]:.4f}" for key in METRICS
            ), flush=True)
        record_epoch(output_dir / "history.csv", epoch, train_results, valid_results, seconds, THRESHOLD)
        plot_history(output_dir / "history.csv")
        improved = np.isfinite(valid_results["iou"]) and valid_results["iou"] > best_iou
        config = json.loads((output_dir / "config.json").read_text())
        if improved:
            best_iou = valid_results["iou"]
            save_checkpoint(output_dir / "best.pt", model, optimizer, epoch, best_iou, config)
        save_checkpoint(latest, model, optimizer, epoch, best_iou, config)
        print(f"Epoch compute time: {seconds / 60:.2f} minutes", flush=True)


# #### Protect experiment identities and prevent accidental checkpoint overwrites.
def run_split(train_manifest, valid_manifest, device, output_dir, fold, encoder):
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "mode": MODE, "fold": fold, "n_folds": N_FOLDS if MODE == "cross_validation" else None,
        "seed": SEED, "batch_size": BATCH, "learning_rate": ETTA,
        "threshold": THRESHOLD, "encoder": encoder, "loss": "BCEWithLogitsLoss",
        "split_digest": hashlib.sha256(
            (train_manifest[["x_path", "y_path", "error"]].to_csv(index=False)
             + "\nVALIDATION\n"
             + valid_manifest[["x_path", "y_path", "error"]].to_csv(index=False)).encode()
        ).hexdigest(),
    }
    config_path = output_dir / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Settings differ from saved run: {output_dir}; choose a new RUN_DIR")
    if not RESUME and any((output_dir / name).exists() for name in ("latest.pt", "best.pt", "history.csv")):
        raise FileExistsError(f"Existing results: {output_dir}; set RESUME=True or use a new RUN_DIR")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    set_seed(SEED)
    setup = pre_set(train_manifest, valid_manifest, device)
    model = build_model(
        device, pretrained=not (RESUME and (output_dir / "latest.pt").exists()), encoder=encoder
    )
    criterion, optimizer = build_train_tools(model)
    run_training(setup, model, criterion, optimizer, output_dir, RESUME)


def copy_resume_run(source_dir, run_dir, encoder):
    if not RESUME or MODE != "cross_validation":
        raise ValueError("--resume-from requires cross-validation with RESUME=True")
    source_dir = source_dir.resolve()
    run_dir = run_dir.resolve()
    if run_dir == source_dir or source_dir in run_dir.parents or run_dir.exists():
        raise FileExistsError("--resume-from requires a new destination outside the source run")
    required = [source_dir / "folds.csv"]
    for fold in range(1, N_FOLDS + 1):
        fold_dir = source_dir / f"fold_{fold}"
        required.extend(fold_dir / name for name in ("config.json", "latest.pt", "best.pt", "history.csv"))
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Cannot resume all folds: missing {path}")

    run_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".resume-", dir=run_dir.parent) as temporary:
        copied = p(temporary) / "run"
        copied.mkdir()
        for path in required:
            target = copied / path.relative_to(source_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            if target.name == "config.json":
                config = json.loads(target.read_text())
                if config.get("encoder") != encoder:
                    raise ValueError(f"Checkpoint run uses a different encoder: {path.parent}")
                previous_batch = config["batch_size"]
                config["batch_size"] = BATCH
                target.write_text(json.dumps(config, indent=2) + "\n")
                print(f"{target.parent.name}: continuing from batch {previous_batch} with batch {BATCH}")
        copied.rename(run_dir)
    print(f"Copied checkpoints from {source_dir} to {run_dir}", flush=True)


# #### Four independent runs; official validation data is not read in CV mode.
def main(encoder="resnet18", run_dir=None, resume_from=None):
    if resume_from is not None and run_dir is None:
        raise ValueError("--resume-from requires a new --run-dir")
    if run_dir is None:
        run_dir = RUN_DIR if encoder == "resnet18" else RUN_DIR.with_name(f"{RUN_DIR.name}_{encoder}")
    if MODE not in ("cross_validation", "holdout"):
        raise ValueError("MODE must be cross_validation or holdout")
    if type(EPOCHS) is not int or EPOCHS < 1:
        raise ValueError("EPOCHS must be a positive integer")
    if not 0 < THRESHOLD < 1:
        raise ValueError("THRESHOLD must be strictly between 0 and 1")
    device = set_params(CPU_THREADS, DEVICE)
    train_manifest = pd.read_pickle(TRAIN_MANIFEST)
    if resume_from is not None:
        copy_resume_run(resume_from, run_dir, encoder)
    if MODE == "cross_validation":
        folds = assign_folds(train_manifest, run_dir / "folds.csv", N_FOLDS, SEED)
        print("Random tile folds; scene/geographic independence is not established.", flush=True)
        for fold in range(1, N_FOLDS + 1):
            run_split(
                folds.loc[folds["fold"] != fold], folds.loc[folds["fold"] == fold],
                device, run_dir / f"fold_{fold}", fold, encoder,
            )
        summarize_folds(run_dir, N_FOLDS)
    else:
        run_split(train_manifest, pd.read_pickle(VALID_MANIFEST), device, run_dir, None, encoder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the GLID U-Net")
    parser.add_argument("--encoder", choices=ENCODERS, default="resnet18")
    parser.add_argument("--run-dir", type=p)
    parser.add_argument("--resume-from", type=p, help="Copy an existing CV run to a new --run-dir before resuming")
    args = parser.parse_args()
    main(args.encoder, args.run_dir, args.resume_from)
