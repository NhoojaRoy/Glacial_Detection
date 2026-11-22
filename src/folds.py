# #### Fixed random tile folds, persisted with the image-mask identities.
from pathlib import Path

import numpy as np
import pandas as pd


def assign_folds(manifest, path, n_folds=4, seed=45):
    clean = manifest.loc[manifest["error"] == "", ["x_path", "y_path"]].copy()
    clean = clean.astype(str).reset_index(drop=True)
    if len(clean) < n_folds or n_folds < 2:
        raise ValueError("Need at least two folds and one sample per fold")
    if clean["x_path"].duplicated().any() or clean["y_path"].duplicated().any():
        raise ValueError("Duplicate image or mask paths would leak between folds")

    # Shuffle once, not once per epoch; every row belongs to one held-out fold.
    assignments = np.empty(len(clean), dtype=int)
    indices = np.random.default_rng(seed).permutation(len(clean))
    for fold, subset in enumerate(np.array_split(indices, n_folds), start=1):
        assignments[subset] = fold
    clean["fold"] = assignments
    path = Path(path)
    if path.exists():
        saved = pd.read_csv(path, dtype={"x_path": str, "y_path": str})
        if not saved.equals(clean):
            raise ValueError("Saved folds differ from this manifest, seed, or fold count; use a new run directory")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        clean.to_csv(path, index=False)
    clean["error"] = ""
    return clean
