import torch
from src.segmentation_metrics import SegmentationMetrics


# #### The same configurable threshold is used for training and validation metrics.
def train_one_epoch(model, loader, criterion, optimizer, device, threshold=0.5):
    model.train()
    metrics = SegmentationMetrics(threshold=threshold)
    total_loss = 0.0
    total_pixels = 0

    for images, masks in loader:
        images = images.to(device) #put data on the same memory as the model
        masks = masks.to(device)

        optimizer.zero_grad(set_to_none=True) #reset grad so that for each batch we have a separate set of grads to update.
        logits = model(images)

        loss = criterion(logits, masks)
        if not torch.isfinite(loss).item():
            raise RuntimeError("Training loss became NaN or infinite")

        loss.backward()
        optimizer.step()

        # #### Confirm actual compute devices and memory after the first update.
        if total_pixels == 0:
            print(
                f"Training devices | Model: {next(model.parameters()).device} | "
                f"Images: {images.device} | Masks: {masks.device} | "
                f"Logits: {logits.device} | Batch: {images.shape[0]}",
                flush=True,
            )
            if images.is_cuda:
                print(
                    f"GPU memory allocated: "
                    f"{torch.cuda.memory_allocated(images.device) / 1024**3:.2f} GiB | "
                    f"Reserved: {torch.cuda.memory_reserved(images.device) / 1024**3:.2f} GiB",
                    flush=True,
                )

        pixel_count = masks.numel()
        total_loss += loss.item() * pixel_count
        total_pixels += pixel_count
        metrics.update(logits.detach(), masks)

    if total_pixels == 0:
        raise ValueError("Training loader produced no pixels")

    results = metrics.compute() #--> gives our dice nad IOU scores from segmentation_metrics
    results["loss"] = total_loss / total_pixels

    return results

# #### Validation measures the same metrics without changing model weights.
@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device, threshold=0.5):
    # Use evaluation behaviour:
    # batch normalization uses its stored running statistics,
    # and dropout, if present, is disabled.
    model.eval()

    metrics = SegmentationMetrics(threshold=threshold)
    total_loss = 0.0
    total_pixels = 0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        loss = criterion(logits, masks)

        if not torch.isfinite(loss).item():
            raise RuntimeError("Validation loss became NaN or infinite")

        # Convert the batch mean loss into a sum over its pixels.
        pixel_count = masks.numel()
        total_loss += loss.item() * pixel_count
        total_pixels += pixel_count

        metrics.update(logits, masks)

    if total_pixels == 0:
        raise ValueError("Validation loader produced no pixels")

    results = metrics.compute()
    results["loss"] = total_loss / total_pixels

    return results
