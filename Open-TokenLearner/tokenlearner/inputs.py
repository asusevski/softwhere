"""ImageNet training inputs shared by both classifiers."""

import torch


class NormalizeBatch:
    """Normalize a batch of RGB bytes on its destination device in FP32."""

    def __init__(self, device):
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def __call__(self, images):
        if images.dtype != torch.uint8:
            raise TypeError("Batch normalization expects uint8 RGB images")
        return images.float().div_(255).sub_(self.mean).div_(self.std)
