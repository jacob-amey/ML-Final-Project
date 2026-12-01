"""Single deterministic image contract shared by cache, evaluation and website."""

import random
from PIL import Image, ImageOps
import torch

PREPROCESSING_VERSION = "exif_rgb_letterbox_bilinear_v1"


def prepare_pil(source, size):
    source.seek(0)
    image = ImageOps.exif_transpose(source).convert("RGB")
    return ImageOps.pad(image, (size, size), method=Image.Resampling.BILINEAR, color=(128, 128, 128))


def image_bytes(path, size):
    with Image.open(path) as image:
        return prepare_pil(image, size).tobytes()


def prepare_batch(raw, spec, device="cpu", augmentation="none"):
    """Accept NHWC uint8 and produce standardized NCHW float32 tensors."""
    if spec["version"] != PREPROCESSING_VERSION:
        raise ValueError("Unsupported image preprocessing version")
    x = raw.to(device=device, dtype=torch.float32).permute(0, 3, 1, 2).div_(255)
    if augmentation != "none":
        # Reflections and quarter turns preserve whole-image symptom information.
        count = x.shape[0]
        horizontal = (torch.rand(count) < .5).to(device)[:, None, None, None]
        vertical = (torch.rand(count) < .5).to(device)[:, None, None, None]
        x = torch.where(horizontal, x.flip(-1), x)
        x = torch.where(vertical, x.flip(-2), x)
        x = torch.rot90(x, random.randrange(4), (-2, -1))
        if augmentation in {"dihedral_color", "dihedral_capture", "dihedral_capture_mixed"}:
            brightness = (.9 + .2 * torch.rand(count)).to(device)[:, None, None, None]
            contrast = (.9 + .2 * torch.rand(count)).to(device)[:, None, None, None]
            centers = x.mean(dim=(-2, -1), keepdim=True)
            x = ((x - centers) * contrast + centers).mul(brightness).clamp_(0, 1)
        elif augmentation != "dihedral":
            raise ValueError(f"Unsupported augmentation: {augmentation}")
        if augmentation in {"dihedral_capture", "dihedral_capture_mixed"} and random.random() < .45:
            mixed = augmentation == "dihedral_capture_mixed"
            lower = .51 if mixed else .60
            side = random.randrange(round(x.shape[-1] * lower), round(x.shape[-1] * .82))
            original_size = x.shape[-2:]
            x = torch.nn.functional.interpolate(x, size=(side, side), mode="bilinear", align_corners=False)
            x = torch.nn.functional.interpolate(x, size=original_size, mode="bilinear", align_corners=False)
            if mixed and random.random() < .5:
                x = torch.nn.functional.avg_pool2d(x, kernel_size=3, stride=1, padding=1, count_include_pad=False)
    mean = torch.tensor(spec["mean"], device=device, dtype=torch.float32)[None, :, None, None]
    std = torch.tensor(spec["std"], device=device, dtype=torch.float32)[None, :, None, None]
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


def image_tensor(path, spec, device="cpu"):
    size = spec["input_size"]
    raw = torch.frombuffer(bytearray(image_bytes(path, size)), dtype=torch.uint8).reshape(1, size, size, 3)
    return prepare_batch(raw, spec, device)
