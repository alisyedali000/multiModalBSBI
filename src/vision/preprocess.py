"""Image preprocessing for CLIP and data loaders."""
from __future__ import annotations

from pathlib import Path

import cv2
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import CLIPProcessor

from src.config import IMAGES_DIR


def get_clip_processor() -> CLIPProcessor:
    from src.config import CLIP_MODEL_NAME
    return CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)


def get_eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711],
        ),
    ])


def get_train_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711],
        ),
    ])


def build_manifest(images_dir: Path | None = None) -> pd.DataFrame:
    root = images_dir or IMAGES_DIR
    rows = []
    for img_path in sorted(root.rglob("*.png")):
        if img_path.name == "Others.png":
            continue
        rel = img_path.relative_to(root)
        parts = rel.parts
        if len(parts) < 3:
            continue
        floor, location = parts[0], parts[1]
        rows.append({
            "image_path": str(img_path),
            "floor": floor.replace("GroundLevel", "Ground Level"),
            "location": location,
            "dataset_folder": f"{floor}/{location}",
            "category": _infer_category(location),
        })
    return pd.DataFrame(rows)


def _infer_category(location: str) -> str:
    loc_l = location.lower()
    if "classroom" in loc_l:
        return "classroom"
    if "lounge" in loc_l:
        return "lounge"
    if "library" in loc_l:
        return "library"
    if "reception" in loc_l:
        return "reception"
    if "auditorium" in loc_l:
        return "auditorium"
    if "services" in loc_l or "advisory" in loc_l or "coordinator" in loc_l or "exams" in loc_l:
        return "services"
    if "prayer" in loc_l:
        return "prayer_room"
    if "studio" in loc_l:
        return "studio"
    if "stage" in loc_l or "dome" in loc_l:
        return "event_space"
    return "facility"


class CampusImageDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame, transform=None):
        self.manifest = manifest.reset_index(drop=True)
        self.transform = transform or get_eval_transform()

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int):
        row = self.manifest.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, row["dataset_folder"], row["image_path"]


def make_dataloader(manifest: pd.DataFrame, batch_size: int = 16, shuffle: bool = False) -> DataLoader:
    ds = CampusImageDataset(manifest)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def load_image_for_clip(image_input) -> Image.Image:
    """Load PIL image from path, bytes, PIL Image, or file-like (e.g. Streamlit UploadedFile)."""
    import io

    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")
    if isinstance(image_input, (str, Path)):
        return Image.open(image_input).convert("RGB")
    if isinstance(image_input, bytes):
        return Image.open(io.BytesIO(image_input)).convert("RGB")
    # Streamlit UploadedFile subclasses io.BytesIO
    if isinstance(image_input, io.BytesIO):
        image_input.seek(0)
        return Image.open(image_input).convert("RGB")
    if hasattr(image_input, "getvalue"):
        return Image.open(io.BytesIO(image_input.getvalue())).convert("RGB")
    if hasattr(image_input, "read"):
        if hasattr(image_input, "seek"):
            image_input.seek(0)
        data = image_input.read()
        if hasattr(image_input, "seek"):
            image_input.seek(0)
        return Image.open(io.BytesIO(data)).convert("RGB")
    raise ValueError(f"Unsupported image input type: {type(image_input)}")


def opencv_preview(path: str | Path) -> None:
    """Utility for exploration notebooks — display normalized preview."""
    img = cv2.imread(str(path))
    if img is not None:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224))
    return img
