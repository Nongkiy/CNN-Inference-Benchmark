"""Image loading and preprocessing for ResNet-18 ImageNet V1 weights."""

from pathlib import Path

from PIL import Image
from torchvision.models import ResNet18_Weights


def load_image(image_path: str | Path):
    """Load an image as RGB and apply the official weight transforms."""
    path = Path(image_path)
    with Image.open(path) as image:
        rgb_image = image.convert("RGB")
        transform = ResNet18_Weights.IMAGENET1K_V1.transforms()
        return transform(rgb_image).unsqueeze(0)
