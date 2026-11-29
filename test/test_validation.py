from pathlib import Path as p

import pandas as pd
import torch
from torch.utils.data import DataLoader

from scripts.GLID_data_builder import GLIDDataset
from src.engine import validate_one_epoch
from src.lake_model import LakeSegmenter


PATHS = {
    'resnet18': p('/hpc/group/mcadoolab/nr203/Nhooja_Projects/satellite-imagery/checkpoints/cv4_batch10'),
    'resnet34': p('/hpc/group/mcadoolab/nr203/Nhooja_Projects/satellite-imagery/checkpoints/cv4_batch10_resnet34'),
}

VALID_MANIFEST = p('/hpc/group/mcadoolab/nr203/Nhooja_Projects/satellite-imagery/manifests/valid.pkl')
OUTPATH = p('/hpc/group/mcadoolab/nr203/Nhooja_Projects/satellite-imagery/output')


def choose_best_fold(path):
    path = p(path)
    best_IOU = -1
    fold_path = None
    for folder in path.iterdir():
        if folder.is_dir() and "fold" in folder.name:
            best_file = folder / 'best.pt'
            checkpoint = torch.load(
                        best_file,
                        map_location="cpu",
                        weights_only=True)
            if checkpoint['best_iou'] > best_IOU:
                best_IOU = checkpoint['best_iou']
                fold_path = folder
    return best_IOU, fold_path


def evaluate_on_validation(validation_path, checkpoint_path, encoder="resnet18", batch_size=10, threshold=0.5, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    manifest = pd.read_pickle(validation_path)
    dataset = GLIDDataset(manifest)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=2)

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = LakeSegmenter(pretrained=False, encoder=encoder).to(device)
    model.load_state_dict(state["model_state"])

    criterion = torch.nn.BCEWithLogitsLoss()
    results = validate_one_epoch(model, loader, criterion, device, threshold)
    return results


if __name__ == '__main__':
    rows = []
    for encoder in PATHS.keys():
        folder = PATHS[encoder]
        cv_best_iou, fold_path = choose_best_fold(folder)
        checkpoint_path = fold_path / 'best.pt'

        results = evaluate_on_validation(VALID_MANIFEST, checkpoint_path, encoder=encoder)
        rows.append({"encoder": encoder, "best_fold": fold_path.name, "cv_best_iou": cv_best_iou,**results,})
        print(f"{encoder} ({fold_path.name}): lake IoU = {results['iou']:.4f}, dice = {results['dice']:.4f}")
    summary = pd.DataFrame(rows)
    print(summary)
    summary.to_csv(f"{OUTPATH}/holdout_eval_best_fold.csv", index=False)