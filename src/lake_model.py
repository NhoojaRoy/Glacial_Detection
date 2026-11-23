import torch
from torch import nn
import segmentation_models_pytorch as smp


ENCODERS = ("resnet18", "resnet34")


class LakeSegmenter(nn.Module):
    def __init__(self, pretrained=True, encoder="resnet18"):
        super().__init__()
        if encoder not in ENCODERS:
            raise ValueError(f"Unsupported encoder: {encoder}")
        encoder_weights = "imagenet" if pretrained else None
        
        self.network = smp.Unet(
            encoder_name=encoder,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=1,
            activation=None,
        )

        self.register_buffer(
            "mean",
            torch.tensor(
                [0.485, 0.456, 0.406],
                dtype=torch.float32,
            ).view(1, 3, 1, 1),
        )

        self.register_buffer(
            "std",
            torch.tensor(
                [0.229, 0.224, 0.225],
                dtype=torch.float32,
            ).view(1, 3, 1, 1),
        )

    def forward(self, images):
        normalized_images = (images - self.mean) / self.std
        logits = self.network(normalized_images)
        return logits
