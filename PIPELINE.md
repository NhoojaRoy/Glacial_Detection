# Training pipeline

![Method connections and training pipeline](pipeline.png)

#### Batch-size-10 GPU experiment

The current defaults are `BATCH = 10`, `DEVICE = "cuda"`, and output directory `checkpoints/cv4_batch10`. Training fails immediately if CUDA is inaccessible; it does not silently fall back to the CPU. Model forward/backward and loss calculations run on the GPU; file loading, Python coordination, logging, and scalar reporting still use the CPU. The model, image, mask, and logit devices are printed after the first training update in every epoch, alongside allocated/reserved GPU memory. `nvidia-smi` may report different memory totals because it also includes CUDA runtime allocations. Batch 10 is an experiment, not a verified fit on the cluster GPU; reduce it if an out-of-memory error occurs. No automatic retry changes the batch size.

#### Experiment settings

Run `python -m src.GLID_train` from the project root on the cluster. Edit settings in `src/GLID_train.py` first. The default is **four independent runs of 30 epochs each**. No training is launched by importing a module.

- `MODE = "cross_validation"` uses only `manifests/train.pkl`. Valid rows are shuffled once using `SEED` into four balanced, fixed tile folds. With 16,000 eligible samples each run has 12,000 training and 4,000 validation samples. The official validation manifest is not read.
- `MODE = "holdout"` uses the original train/validation manifests. Choose a separate `RUN_DIR` for each experiment.
- `THRESHOLD` controls metrics, not BCE gradients. Keep 0.5 for comparable baseline curves. Threshold selection must use development data; freeze it before independent test evaluation.
- `RESUME = False` starts fresh models from ImageNet encoder weights and refuses to overwrite existing results. `RESUME = True` restores each run's own `latest.pt`, if present; folds without one start fresh. `EPOCHS` is the total target per fold.
- Keep the same manifest, seed, batch size, threshold and learning rate when resuming. Change `RUN_DIR` for a different experiment. Resume is epoch-boundary continuation, not bitwise replay: random-number states and worker order are not restored.
- Manifests contain absolute image paths. Local source changes must be copied/pulled onto the cluster; local training cannot read `/hpc/...` paths.

#### Method connections

```mermaid
flowchart TD
    A[GLID_train.main] --> B[set_params: select device]
    A --> C[Read train manifest]
    C --> D[folds.assign_folds: save or verify folds.csv]
    D --> E[For each held-out fold]
    E --> F[run_split: verify config and seed]
    F --> G[pre_set → GLIDDataset → build_loaders]
    F --> H[build_model → LakeSegmenter]
    H --> I[build_train_tools → BCEWithLogitsLoss + Adam]
    G --> J[run_training]
    I --> J
    J --> K[restore_checkpoint if resuming]
    K --> L[train_one_epoch]
    L --> M[validate_one_epoch]
    M --> N[record_epoch + plot_history]
    N --> O[save best.pt if lake IoU improves; save latest.pt]
    O --> P{More epochs?}
    P -->|Yes| L
    P -->|No| Q{More folds?}
    Q -->|Yes| E
    Q -->|No| R[summarize_folds]
```

#### Image to prediction, and how learning changes it

```mermaid
flowchart TD
    A[Image and binary mask loaded by GLIDDataset] --> B[DataLoader batches image-mask pairs]
    B --> C[Images moved to selected device]
    C --> D[LakeSegmenter.forward: fixed channel normalization]
    D --> E[ResNet-18 encoder: learned feature extraction]
    E --> F[U-Net decoder combines encoder scales]
    F --> G[Segmentation head produces one logit per pixel]
    G --> H[BCEWithLogitsLoss compares logits with masks]
    H --> I[loss.backward stores gradients in parameter.grad]
    I --> J[Adam.step updates encoder, decoder and head weights]
    G --> K[Threshold logits at log t over 1 minus t]
    K --> L[SegmentationMetrics.update accumulates TP FP FN TN]
    L --> M[compute returns lake IoU, background IoU, mIoU, Dice, precision and recall]
```

Weights are internal learned parameters; output logits are scores, not new weights. Sigmoid converts logits to probabilities when a probability map is needed. The engine compares logits directly against the equivalent threshold without calculating sigmoid. Validation uses `model.eval()` and no gradient recording or weight updates.

#### Saved reports

Each `fold_N/` directory contains `config.json`, `history.csv`, `learning_curves.png`, `best.pt`, and `latest.pt`. History includes all training/validation metrics, epoch compute seconds, decision threshold, positive loss drops for decreases, and positive metric changes for increases. Changes are blank when the preceding epoch is unavailable. Histories continue on resume; rows newer than the restored epoch are replaced when re-executed.

`fold_scores.csv` reports each fold's epoch selected by highest validation lake IoU. `cv_summary.csv` reports the mean, sample standard deviation, and defined-score count across those fold-selected results. These are development/model-selection results, not an unbiased untouched-test estimate. Reporting variation across four folds does not by itself provide a confidence interval. A missing class is excluded from mIoU; undefined precision, recall, or lake overlap is recorded as NaN. F1 is omitted because binary F1 equals Dice for these counts.

#### Interpretation and limits

Folds are random tiles: patch-to-scene provenance is unavailable, so spatial independence cannot be established. Exact repeated image or mask paths are rejected, but different files containing overlapping imagery cannot be detected by this split method. Use grouped folds if verified scene identities become available.

Cross-validation tests sensitivity to the split and compares methods under common folds. It requires four fresh model/optimizer instances; never initialize a fold from an earlier GLID-trained checkpoint. Choose the final training recipe using development results, then train a fresh model on all development samples and evaluate once on truly untouched labelled test data. The existing official validation set has already been examined and is not untouched.

#### Verification

Run `python -m unittest discover -s tests -v`. Synthetic tests cover known pixel metrics, threshold changes, empty cases, fixed/disjoint folds, uneven final batches, parameter updates, unchanged validation state, checkpoint restoration, histories, plots, and fold summaries. They do not establish actual-data accuracy, cluster memory requirements, or geographic generalization.
