from pathlib import Path
import torch


# #### Record experiment settings with the saved training state.
def save_checkpoint(path, model, optimizer, epoch, best_iou, config=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state":model.state_dict(),
        "optimizer_state" : optimizer.state_dict(),
        "best_iou":best_iou,
        "config": config
    }
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)
    print(f"Checkpoint saved: {path}")


def restore_checkpoint(path, model, optimizer):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])

    start_epoch = checkpoint["epoch"] + 1
    best_iou = checkpoint["best_iou"]

    print(f"Checkpoint restored: {path}")
    print(f"Resuming at epoch: {start_epoch}")
    print(f"Best validation IoU: {best_iou:.4f}")
    return start_epoch, best_iou
