"""FP32, normalized BF16 or RGB-byte input transport for the Stage 2 replay."""

import torch
from PIL import Image
from torchvision import transforms

if __package__:
    from .softwhere_experiment_utils import DEFAULT_HIGH_RES, image_transform
else:
    from softwhere_experiment_utils import DEFAULT_HIGH_RES, image_transform


def _rgb_bytes(image):
    if not isinstance(image, Image.Image) or image.mode != "RGB":
        raise ValueError("Expected a PIL RGB image")
    return transforms.functional.pil_to_tensor(image).contiguous()


def byte_transform():
    """Keep the reference PIL resize and crop, replacing ToTensor and Normalize."""
    return transforms.Compose([*image_transform().transforms[:-2], _rgb_bytes])


def bf16_transform():
    """Round only after the reference FP32 normalization, in the loader worker."""
    return transforms.Compose([*image_transform().transforms, transforms.ConvertImageDtype(torch.bfloat16)])


class ImageTransport:
    """Copy contiguous NCHW crops and normalize on the requested device."""

    def __init__(self, mode, device):
        types = {"fp32": torch.float32, "uint8": torch.uint8, "bf16": torch.bfloat16}
        if mode not in types:
            raise ValueError("Image transport mode must be fp32, uint8 or bf16")
        self.mode = mode
        self.dtype = types[mode]
        self.device = torch.device(device)
        if mode == "uint8":
            # A 16x16 ramp passes through the exact reference operations once
            # per byte value and channel. No accelerator arithmetic on the floats.
            ramp = Image.frombytes("L", (16, 16), bytes(range(256))).convert("RGB")
            with torch.device("cpu"):
                table = image_transform(16)(ramp)
                offsets = torch.tensor([0, 256, 512], dtype=torch.int32)
            if table.dtype != torch.float32:
                raise RuntimeError("Reference transform must produce FP32")
            self._table = table.flatten().to(self.device)
            self._offsets = offsets.view(1, 3, 1, 1).to(self.device)

    def _check(self, images, device):
        if not isinstance(images, torch.Tensor) or images.dtype != self.dtype:
            raise TypeError(f"Expected {self.dtype} image tensor")
        if (images.device.type != device.type or
                (device.index is not None and device.type != "cpu" and images.device != device)):
            raise ValueError(f"Expected image tensor on {device}")
        if (images.ndim != 4 or images.shape[1] != 3 or not images.numel()
                or not images.is_contiguous()):
            raise ValueError("Expected a nonempty contiguous NCHW RGB batch")

    def copy(self, images):
        """Transfer the host payload without converting its dtype."""
        self._check(images, torch.device("cpu"))
        return images.to(self.device)

    def normalize(self, images):
        """Recover FP32 selector input, widening normalized BF16 on the target."""
        self._check(images, self.device)
        if self.mode == "fp32":
            return images
        if self.mode == "bf16":
            return images.float()
        indices = images.to(torch.int32).add_(self._offsets)
        return torch.index_select(self._table, 0, indices.flatten()).view_as(images)

    def verify(self):
        """Check exact FP32 bits after the declared host rounding, if any."""
        # RGB interleaving advances each channel by three, coprime to 256.
        size = DEFAULT_HIGH_RES
        length = size * size * 3
        pixels = (bytes(range(256)) * ((length + 255) // 256))[:length]
        image = Image.frombytes("RGB", (size, size), pixels)
        expected = image_transform()(image).unsqueeze(0)
        payload = byte_transform()(image).unsqueeze(0) if self.mode == "uint8" else expected
        if self.mode == "bf16":
            payload = bf16_transform()(image).unsqueeze(0)
            expected = expected.bfloat16().float()
        copied = self.copy(payload)
        result = self.normalize(copied)
        if (result.device != copied.device or result.dtype != torch.float32
                or expected.dtype != torch.float32 or not result.is_contiguous()
                or not torch.equal(result.cpu().view(torch.int32), expected.view(torch.int32))):
            raise RuntimeError(f"{self.mode} transport failed exact FP32 normalization verification")
