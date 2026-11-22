# #### Regression checks for metrics, fold isolation, history, and continuation.
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.checkpoint import restore_checkpoint, save_checkpoint
from src.engine import train_one_epoch, validate_one_epoch
from src.folds import assign_folds
from src.history import plot_history, record_epoch, summarize_folds
from src.segmentation_metrics import SegmentationMetrics


class TrainingTests(unittest.TestCase):
    def test_metrics_and_threshold(self):
        logits = torch.logit(torch.tensor([0.9, 0.6, 0.2, 0.8]))
        masks = torch.tensor([1., 0., 1., 0.])
        metrics = SegmentationMetrics()
        metrics.update(logits[:2], masks[:2])
        metrics.update(logits[2:], masks[2:])
        result = metrics.compute()
        self.assertEqual((metrics.tp, metrics.fp, metrics.fn, metrics.tn), (1, 2, 1, 0))
        self.assertAlmostEqual(result['iou'], 0.25)
        self.assertAlmostEqual(result['dice'], 0.4)
        self.assertAlmostEqual(result['precision'], 1 / 3)
        self.assertAlmostEqual(result['recall'], 0.5)
        self.assertAlmostEqual(result['miou'], 0.125)
        stricter = SegmentationMetrics(0.7)
        stricter.update(logits, masks)
        self.assertEqual(stricter.fp, 1)
        with self.assertRaises(ValueError):
            SegmentationMetrics(1)
        empty = SegmentationMetrics()
        self.assertTrue(math.isnan(empty.compute()['miou']))
        empty.update(torch.tensor([-1.]), torch.tensor([0.]))
        self.assertTrue(math.isnan(empty.compute()['iou']))
        self.assertEqual(empty.compute()['miou'], 1)

    def test_fixed_disjoint_folds(self):
        frame = pd.DataFrame({
            'x_path': [f'image{i}' for i in range(16)],
            'y_path': [f'mask{i}' for i in range(16)], 'error': [''] * 16,
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'folds.csv'
            folds = assign_folds(frame, path)
            pd.testing.assert_frame_equal(folds, assign_folds(frame, path))
            self.assertEqual(folds.groupby('fold').size().tolist(), [4] * 4)
            held_out = []
            for fold in range(1, 5):
                train = set(folds.loc[folds.fold != fold, 'x_path'])
                valid = set(folds.loc[folds.fold == fold, 'x_path'])
                self.assertFalse(train & valid)
                held_out.extend(valid)
            self.assertEqual(len(set(held_out)), 16)
            with self.assertRaises(ValueError):
                assign_folds(frame.iloc[::-1], path)
            with self.assertRaises(ValueError):
                assign_folds(pd.concat([frame, frame.iloc[:1]]), Path(directory) / 'other.csv')

    # #### Check the batch-size setting and the no-CPU-fallback policy.
    def test_gpu_required_and_batch_ten(self):
        from src import GLID_train as training
        self.assertEqual(training.BATCH, 10)
        self.assertEqual(training.DEVICE, "cuda")
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "no GPU"):
                training.set_params(2, "cuda")
        dataset = TensorDataset(torch.zeros(21, 3, 4, 4), torch.zeros(21, 1, 4, 4))
        train, valid = training.build_loaders(dataset, dataset, training.set_data_param(0, 10))
        self.assertEqual([len(images) for images, masks in train], [10, 10, 1])
        self.assertEqual(len(valid), 3)

    def test_cross_validation_runner_and_resume(self):
        from src import GLID_train as training
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for i in range(8):
                image_path = root / f"image_{i}.png"
                mask_path = root / f"mask_{i}.png"
                Image.fromarray(np.full((8, 8, 3), 100 + i, dtype=np.uint8)).save(image_path)
                mask = np.zeros((8, 8), dtype=np.uint8)
                mask[:, :4] = 255
                Image.fromarray(mask).save(mask_path)
                rows.append({"x_path": str(image_path), "y_path": str(mask_path), "error": ""})
            manifest = root / 'train.pkl'
            pd.DataFrame(rows).to_pickle(manifest)
            settings = dict(TRAIN_MANIFEST=manifest, VALID_MANIFEST=root / 'must_not_be_read.pkl',
                            RUN_DIR=root / 'run', DEVICE='cpu', EPOCHS=1, BATCH=2,
                            NUM_WORKERS=0, RESUME=False)
            def tiny_model(device, pretrained=True):
                return torch.nn.Conv2d(3, 1, 1).to(device)
            with patch.multiple(training, **settings), patch.object(training, 'build_model', side_effect=tiny_model) as builder:
                training.main()
                self.assertEqual(builder.call_count, 4)
                with self.assertRaises(FileExistsError):
                    training.main()
            with patch.multiple(training, **dict(settings, RESUME=True, EPOCHS=2)), patch.object(training, 'build_model', side_effect=tiny_model):
                training.main()
            for fold in range(1, 5):
                history = pd.read_csv(root / f'run/fold_{fold}/history.csv')
                self.assertEqual(history.epoch.tolist(), [1, 2])
                checkpoint = torch.load(root / f'run/fold_{fold}/latest.pt', weights_only=True)
                self.assertEqual(checkpoint['epoch'], 2)
                self.assertEqual(checkpoint['config']['fold'], fold)

    def test_training_validation_checkpoint_history(self):
        torch.manual_seed(1)
        model = torch.nn.Conv2d(3, 1, 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = torch.nn.BCEWithLogitsLoss()
        images = torch.randn(3, 3, 4, 4)
        masks = (images[:, :1] > 0).float()
        loader = DataLoader(TensorDataset(images, masks), batch_size=2)
        device = torch.device('cpu')
        before = model.weight.detach().clone()
        train = train_one_epoch(model, loader, criterion, optimizer, device, 0.6)
        self.assertFalse(torch.equal(before, model.weight))
        before_validation = {key: value.clone() for key, value in model.state_dict().items()}
        valid = validate_one_epoch(model, loader, criterion, device, 0.6)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before_validation[key]))
        with torch.no_grad():
            expected = criterion(model(images), masks).item()
        self.assertAlmostEqual(valid['loss'], expected, places=6)
        self.assertEqual(optimizer.state[model.weight]['step'].item(), 2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_checkpoint(root / 'latest.pt', model, optimizer, 2, valid['iou'], {'threshold': 0.6})
            restored = torch.nn.Conv2d(3, 1, 1)
            new_optimizer = torch.optim.Adam(restored.parameters())
            epoch, score = restore_checkpoint(root / 'latest.pt', restored, new_optimizer)
            self.assertEqual(epoch, 3)
            for key, value in restored.state_dict().items():
                self.assertTrue(torch.equal(value, model.state_dict()[key]))
            self.assertTrue(torch.equal(new_optimizer.state[restored.weight]['exp_avg'], optimizer.state[model.weight]['exp_avg']))
            for fold in range(1, 5):
                path = root / f'fold_{fold}/history.csv'
                record_epoch(path, 1, train, valid, 1.2, 0.6)
                improved = dict(valid, loss=valid['loss'] - 0.1)
                record_epoch(path, 2, train, improved, 1.1, 0.6)
                record_epoch(path, 2, train, improved, 1.1, 0.6)
                history = pd.read_csv(path)
                self.assertEqual(len(history), 2)
                self.assertAlmostEqual(history.iloc[-1]['valid_loss_drop'], 0.1)
                plot_history(path)
                self.assertTrue(path.with_name('learning_curves.png').is_file())
            summarize_folds(root, 4)
            self.assertTrue((root / 'cv_summary.csv').is_file())


if __name__ == '__main__':
    unittest.main()
