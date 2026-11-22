import torch

class SegmentationMetrics:
    def __init__(self):
        self.reset()

    def reset(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0

    @torch.no_grad()
    def update(self, logits, masks):
        if logits.shape != masks.shape:
            raise ValueError("Logits and masks must have the same shape")

        # A logit >= 0 corresponds to a sigmoid probability >= 0.5.
        predicted_lake = logits >= 0
        actual_lake = masks == 1

        self.tp += (predicted_lake & actual_lake).sum().item()
        self.fp += (predicted_lake & ~actual_lake).sum().item()
        self.fn += (~predicted_lake & actual_lake).sum().item()

    def compute(self):
        union = self.tp + self.fp + self.fn
        dice_denominator = 2 * self.tp + self.fp + self.fn

        return {
            "iou": self.tp / union if union > 0 else float("nan"),
            "dice": (
                2 * self.tp / dice_denominator
                if dice_denominator > 0
                else float("nan")
            ),
        }