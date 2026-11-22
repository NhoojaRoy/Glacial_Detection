# #### Thresholded pixel metrics; counts are accumulated across an epoch.
import math

import torch


class SegmentationMetrics:
    def __init__(self, threshold=0.5):
        if not 0 < threshold < 1:
            raise ValueError("threshold must be strictly between 0 and 1")
        self.logit_threshold = math.log(threshold / (1 - threshold))
        self.reset()

    def reset(self):
        self.tp = self.fp = self.fn = self.tn = 0

    @torch.no_grad()
    def update(self, logits, masks):
        if logits.shape != masks.shape:
            raise ValueError("Logits and masks must have the same shape")
        predicted = logits >= self.logit_threshold
        actual = masks == 1
        self.tp += (predicted & actual).sum().item()
        self.fp += (predicted & ~actual).sum().item()
        self.fn += (~predicted & actual).sum().item()
        self.tn += (~predicted & ~actual).sum().item()

    def compute(self):
        def divide(numerator, denominator):
            return numerator / denominator if denominator else float("nan")

        lake_iou = divide(self.tp, self.tp + self.fp + self.fn)
        background_iou = divide(self.tn, self.tn + self.fp + self.fn)
        defined = [x for x in (lake_iou, background_iou) if math.isfinite(x)]
        return {
            "iou": lake_iou,
            "background_iou": background_iou,
            "miou": sum(defined) / len(defined) if defined else float("nan"),
            "dice": divide(2 * self.tp, 2 * self.tp + self.fp + self.fn),
            "precision": divide(self.tp, self.tp + self.fp),
            "recall": divide(self.tp, self.tp + self.fn),
        }
