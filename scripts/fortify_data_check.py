from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from scripts.GLID_data_builder import buildDirectory, GLIDDataset

T_images= Path("/hpc/group/mcadoolab/nr203/Nhooja_Projects/satellite-imagery/data_GLID__/data/extracted/images")
T_masks= Path("/hpc/group/mcadoolab/nr203/Nhooja_Projects/satellite-imagery/data_GLID__/data/extracted/labels")
V_images = Path("/hpc/group/mcadoolab/nr203/Nhooja_Projects/satellite-imagery/data_GLID__/validation/images")
V_masks= Path("/hpc/group/mcadoolab/nr203/Nhooja_Projects/satellite-imagery/data_GLID__/validation/labels")

SEED = 42
NUM_WORKERS = 0
BATCH_SIZE = 2
CPU_THREADS = 1
DEVICE = "cpu"
EPOCHS = 10
LEARNING_RATE = 1e-4

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# def set_data_param(num_workers: int, batch_size: int):
#     """Validate and return settings for our future DataLoaders."""
#     if type(num_workers) is not int or num_workers < 0:
#         raise ValueError("num_workers must be an integer >= 0.")
#     if type(batch_size) is not int or batch_size < 1:
#         raise ValueError("batch_size must be a positive integer.")
#     return {"num_workers": num_workers, "batch_size": batch_size}

def set_device_param(cpu_threads, device="cuda"):
    """Set CPU threading and return the requested available device."""
    if type(cpu_threads) is not int or cpu_threads < 1:
        raise ValueError("cpu_threads must be a positive integer.")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be 'cpu' or 'cuda'.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but no CUDA GPU is accessible.")

    torch.set_num_threads(cpu_threads)
    return torch.device(device)

# def train_init(image=TRAIN_IMAGES, labels=TRAIN_MASKS, dataset=None):
#     """Reuse an existing GLIDDataset or build one from image/mask folders."""
#     if dataset is not None:
#         if not isinstance(dataset, GLIDDataset):
#             raise TypeError("dataset must be a GLIDDataset instance.")
#         return dataset
#     manifest = buildDirectory(image, labels)
#     return GLIDDataset(manifest)

# def valid_init(image=VALID_IMAGES, labels=VALID_MASKS, dataset=None):
#     """Reuse an existing validation dataset or build it from folders."""
#     return train_init(image, labels, dataset=dataset)


# def check_batch(name, loader):
#     """Check one batch, without retaining its tensors or training a model."""
#     images, masks = next(iter(loader))
#     print(f"{name} images: {images.shape}, {images.dtype}", flush=True)
#     print(f"{name} masks: {masks.shape}, {masks.dtype}", flush=True)

#     if images.ndim != 4 or masks.ndim != 4:
#         raise ValueError(f"{name}: expected [batch, channels, height, width].")
#     if images.shape[0] != masks.shape[0] or images.shape[-2:] != masks.shape[-2:]:
#         raise ValueError(f"{name}: image and mask batch/spatial dimensions differ.")
#     if images.shape[1] != 3 or masks.shape[1] != 1:
#         raise ValueError(f"{name}: expected RGB images and single-channel masks.")
#     if images.dtype != torch.float32 or masks.dtype != torch.float32:
#         raise ValueError(f"{name}: expected float32 images and masks.")
#     if not torch.isfinite(images).all() or not ((images >= 0) & (images <= 1)).all():
#         raise ValueError(f"{name}: image values must be finite and in [0, 1].")
#     if not ((masks == 0) | (masks == 1)).all():
#         raise ValueError(f"{name}: mask values must be 0 or 1.")

#     print(f"{name} image range: {images.min().item()} to {images.max().item()}")
#     print(f"{name} mask values: {masks.unique().tolist()}")
#     print(f"{name} batch check passed.", flush=True)

def pre_set(
    train_dataset=None,
    valid_dataset=None,
    train_images=TRAIN_IMAGES,
    train_masks=TRAIN_MASKS,
    valid_images=VALID_IMAGES,
    valid_masks=VALID_MASKS,
):
    """Print and return the current setup; do not start training.
    Supply GLIDDataset instances to reuse existing datasets.
    """

    loader_params = set_data_param(NUM_WORKERS, BATCH_SIZE)
    if type(EPOCHS) is not int or EPOCHS < 1:
        raise ValueError("EPOCHS must be a positive integer.")
    if not np.isfinite(LEARNING_RATE) or LEARNING_RATE <= 0:
        raise ValueError("LEARNING_RATE must be finite and positive.")
    device = set_device_param(CPU_THREADS, DEVICE)
    set_seed(SEED)

    train_dataset = train_init(train_images, train_masks, dataset=train_dataset)
    valid_dataset = valid_init(valid_images, valid_masks, dataset=valid_dataset)

    if len(train_dataset) == 0 or len(valid_dataset) == 0:
        raise ValueError("Training and validation datasets must have valid samples.")

    setup = {
        "train_dataset": train_dataset,
        "valid_dataset": valid_dataset,
        "loader_params": loader_params,
        "device": device,
        "cpu_threads": CPU_THREADS,
        "seed": SEED,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
    }

    print("Current training setup", flush=True)
    print(f"Training dataset: {type(train_dataset).__name__}, {len(train_dataset)} samples")
    print(f"Validation dataset: {type(valid_dataset).__name__}, {len(valid_dataset)} samples")
    print(f"Loader settings: {loader_params}")
    print(f"Device: {device}")
    print(f"CPU threads: {CPU_THREADS}")
    print(f"Seed: {SEED}")
    print(f"Planned epochs: {EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")
    print("Setup ready. No DataLoaders, model, or training started.", flush=True)
    return setup

if __name__ == "__main__":
    setup = pre_set()
    train_loader, valid_loader = build_loaders(setup)
    check_batch("Training", train_loader)
    check_batch("Validation", valid_loader)
    print("DataLoader checkpoint complete. No model or training started.")