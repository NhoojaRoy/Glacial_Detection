import torch
from torch.utils.data import DataLoader
import pandas as pd
from scripts.GLID_data_builder import GLIDDataset, buildDirectory
from src.lake_model import LakeSegmenter
import random
import numpy as np
from pathlib import Path as p
from src.engine import train_one_epoch, validate_one_epoch
from src.checkpoint import save_checkpoint, restore_checkpoint

ti_dir = p('/hpc/group/mcadoolab/nr203/Nhooja_Projects/satellite-imagery/data_GLID__/data/images')
tm_dir = p('/hpc/group/mcadoolab/nr203/Nhooja_Projects/satellite-imagery/data_GLID__/data/labels')

vi_dir = p('/hpc/group/mcadoolab/nr203/Nhooja_Projects/satellite-imagery/data_GLID__/validation/images')
vm_dir = p('/hpc/group/mcadoolab/nr203/Nhooja_Projects/satellite-imagery/data_GLID__/validation/labels')


MANIFEST_DIR = p('/hpc/group/mcadoolab/nr203/Nhooja_Projects/satellite-imagery/manifests')
TRAIN_MANIFEST = MANIFEST_DIR / "train.pkl"
VALID_MANIFEST = MANIFEST_DIR / "valid.pkl"

CHECKPOINT_DIR = (
    p(__file__).resolve().parents[1]
    / "checkpoints"
    / "baseline_2epochs"
)


RESUME_FROM = CHECKPOINT_DIR / "latest.pt"

EPOCHS = 1
SEED = 45

ETTA = 1e-4
DEVICE = "cuda"
BATCH = 4
CPU_THREADS = 2
NUM_WORKERS = 0


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): 
        torch.cuda.manual_seed_all(seed)
    ## Note to self: torch.cuda.manual_seed_all(seed) initializes the same seed across all avalilable GPUs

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
    selected_device = torch.device(device)
    print('\n')
    print('Device Diagnostics')
    print('-'*50)
    print("CPU threads set to:", cpu_threads)
    print("Selected PyTorch device:", selected_device)
    print('-'*50)
    return selected_device

def set_data_param(num_workers, batch_size):
    return {"num_workers": num_workers, "batch_size": batch_size}

def build_loaders(train_dataset, valid_dataset, loader_params):
    train_loader = DataLoader( train_dataset,
                                shuffle= True,
                                **loader_params)

    valid_loader = DataLoader( valid_dataset,
                                shuffle= True,
                                **loader_params)
    return train_loader, valid_loader


def pre_set():
    device = set_params(CPU_THREADS, DEVICE)
    set_seed(SEED)
    loader_params = set_data_param(NUM_WORKERS, BATCH)
    
    train_manifest = pd.read_pickle(TRAIN_MANIFEST)
    valid_manifest = pd.read_pickle(VALID_MANIFEST)

    train_dataset = GLIDDataset(train_manifest)
    valid_dataset = GLIDDataset(valid_manifest)

    if len(train_dataset) == 0 or len(valid_dataset) == 0:
        raise ValueError("Training and validation datasets must not be empty")

    train_loader, valid_loader = build_loaders(
        train_dataset,
        valid_dataset,
        loader_params,
    )

    print('Pre-Training Summary:')
    print('-'*50)
    print(f"Device:{device}")
    print(f"Seed:{SEED}")
    print(f"Training samples:{len(train_dataset)}")
    print(f"Validation samples:{len(valid_dataset)}")
    print(f"Batch size:{BATCH}")
    print(f"Training batches:{len(train_loader)}")
    print(f"Validation batches:{len(valid_loader)}")
    print('-'*50)
    return {"device":device, "train_loader" :train_loader, "valid_loader": valid_loader} #Goes into train_one_epoch (loader)
    

def build_model(device):
    model = LakeSegmenter(pretrained=True).to(device)

    total_parameters = sum(parameter.numel()
        for parameter in model.parameters())

    trainable_parameters = sum(parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad)
    
    print('\n')
    print('Model Information')
    print('-'*50)
    print("Model: U-Net with ResNet-18 encoder")
    print(f"Total parameters: {total_parameters:,}")
    print(f"Trainable parameters: {trainable_parameters:,}")
    print(f"Model device: {next(model.parameters()).device}")
    print('-'*50)
    return model #goes into the main train_one_epoch(model = build_model('cuda"))

def build_train_tools(model):
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr = ETTA
    )
    print('\n')
    print('Optimizer Settings')
    print('-'*50)
    print("Loss: Binary cross-entropy with logits")
    print("Optimizer: Adam")
    print(f"Learning rate: {ETTA}")
    print('-'*50)
    return criterion, optimizer #goes into train_one_epcoh(criterion (logit output, labels), optimizer)

def run_training(setup, model, criterion, optimizer):
    start_epoch = 1
    best_iou = float("-inf")

    if RESUME_FROM is not None:
        start_epoch, best_iou = restore_checkpoint(
            RESUME_FROM, model, optimizer
        )

    for epoch in range(start_epoch, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}", flush=True)

        train_results = train_one_epoch(
            model=model,
            loader=setup["train_loader"],
            criterion=criterion,
            optimizer=optimizer,
            device=setup["device"])

        valid_results = validate_one_epoch(
            model=model,
            loader=setup["valid_loader"],
            criterion=criterion,
            device=setup["device"])

        for name, results in (
            ("Training", train_results),
            ("Validation", valid_results),
        ):
            print(
                f"{name} | "
                f"Loss: {results['loss']:.4f} | "
                f"IoU: {results['iou']:.4f} | "
                f"Dice: {results['dice']:.4f}",
                flush=True,
            )

        valid_iou = valid_results["iou"]
        improved = np.isfinite(valid_iou) and valid_iou > best_iou

        if improved:
            best_iou = valid_iou
            save_checkpoint(
                CHECKPOINT_DIR / "best.pt",
                model,
                optimizer,
                epoch,
                best_iou,
            )

        save_checkpoint(
            CHECKPOINT_DIR / "latest.pt",
            model,
            optimizer,
            epoch,
            best_iou,
        )

if __name__ == "__main__":
    setup = pre_set()
    model = build_model(setup["device"])
    criterion, optimizer = build_train_tools(model)
    run_training(setup, model, criterion, optimizer)


    

    
    
