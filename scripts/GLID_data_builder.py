import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


class GLIDDataset(Dataset):
    def __init__(self, manifest):
        clean = manifest[manifest["error"] == ""]
        self.x_paths = clean["x_path"].tolist()
        self.y_paths = clean["y_path"].tolist()
        self.rng = np.random.default_rng(42)

    def __len__(self):
        return len(self.x_paths)

    def __getitem__(self, idx):
        with Image.open(self.x_paths[idx]) as im:
            image = np.array(im.convert("RGB"), dtype=np.uint8)
        with Image.open(self.y_paths[idx]) as lab:
            mask = np.array(lab)
        image = torch.from_numpy(image).permute(2, 0, 1).contiguous().float() / 255.0
        mask = torch.from_numpy((mask == 255).astype(np.float32)).unsqueeze(0)
        return image, mask

    def show_pair(self, n=5, max_side=800):
        if not 1 <= n <= len(self):
            raise ValueError(f"n must be between 1 and {len(self)}.")

        indices = self.rng.choice(len(self), size=n, replace=False)

        for idx in indices:
            idx = int(idx)
            image, mask = self[idx]
            height, width = image.shape[-2:]
            step = max(1, int(np.ceil(max(height, width) / max_side)))

            img = (
                image[:, ::step, ::step]
                .permute(1, 2, 0)
                .contiguous()
                .numpy()
                .copy()
            )
            lake = mask[0, ::step, ::step].numpy().copy()
            del image, mask

            fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=100)

            try:
                axes[0].imshow(img)
                axes[0].set_title(Path(self.x_paths[idx]).name)

                axes[1].imshow(lake, cmap="gray", vmin=0, vmax=1)
                axes[1].set_title("label")

                axes[2].imshow(img)
                axes[2].imshow(
                    np.ma.masked_where(lake == 0, lake),
                    cmap=ListedColormap(["red"]),
                    alpha=0.4,
                    interpolation="nearest",
                )
                axes[2].set_title("overlay")

                for ax in axes:
                    ax.axis("off")

                fig.tight_layout()
                plt.show()
            finally:
                plt.close(fig)

            del fig, axes, ax, img, lake


def buildDirectory(x_dir, y_dir):
    x_dir = Path(x_dir).expanduser().resolve()
    y_dir = Path(y_dir).expanduser().resolve()

    for directory in (x_dir, y_dir):
        if not directory.is_dir():
            raise NotADirectoryError(directory)

    extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

    label_paths = {}

    for path in sorted(y_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in extensions:
            key = path.relative_to(y_dir).with_suffix("")
            if key in label_paths:
                raise ValueError(f"Multiple labels match: {key}")
            label_paths[key] = path
    rows = []

    for x_path in sorted(x_dir.rglob("*")):
        if not x_path.is_file() or x_path.suffix.lower() not in extensions:
            continue

        key = x_path.relative_to(x_dir).with_suffix("")
        y_path = label_paths.get(key)
        row = {
            "x_path": str(x_path),
            "y_path": str(y_path) if y_path is not None else None,
            "image_size": None,
            "label_size": None,
            "sizes_match": None,
            "error": "",
        }

        if y_path is None:
            row["error"] = "missing label"
        else:
            try:
                with Image.open(x_path) as image:
                    row["image_size"] = image.size  # (width, height)

                with Image.open(y_path) as label:
                    row["label_size"] = label.size

                row["sizes_match"] = (
                    row["image_size"] == row["label_size"]
                )

                if not row["sizes_match"]:
                    row["error"] = "image and label dimensions differ"

            except OSError as exc:
                row["error"] = f"could not read dimensions: {exc}"

        rows.append(row)

    return pd.DataFrame(
        rows,
        columns=[
            "x_path",
            "y_path",
            "image_size",
            "label_size",
            "sizes_match",
            "error",
        ],
    )

