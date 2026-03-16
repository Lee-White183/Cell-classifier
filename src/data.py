from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

Image.MAX_IMAGE_PIXELS = None  # avoid DecompressionBombError for large TIFFs

# Accepted image extensions; extend as needed.
ALLOWED_EXTS: Tuple[str, ...] = (
    ".tif",
    ".tiff",
    ".png",
    ".jpg",
    ".jpeg",
)


def _default_label_from_path(path: Path, root_dir: Path) -> str:
    """Infer class label from parent folder or filename prefix."""
    if path.parent != root_dir:
        return path.parent.name
    return path.stem.split("_")[0]


class CellDataset(Dataset):
    def __init__(
        self,
        root_dir: Path,
        transform: Optional[Callable] = None,
        class_names: Optional[Sequence[str]] = None,
        label_from_path: Callable[[Path, Path], str] = _default_label_from_path,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.label_from_path = label_from_path

        self.samples = self._gather_files(self.root_dir)
        if not self.samples:
            raise ValueError(f"No images with extensions {ALLOWED_EXTS} found under {self.root_dir}")

        if class_names:
            self.class_names = list(class_names)
        else:
            labels = [self.label_from_path(p, self.root_dir) for p in self.samples]
            self.class_names = sorted(set(labels))

        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}
        self.labels = [self.class_to_idx[self.label_from_path(p, self.root_dir)] for p in self.samples]

    def _gather_files(self, root_dir: Path) -> List[Path]:
        files: List[Path] = []
        for ext in ALLOWED_EXTS:
            files.extend(root_dir.rglob(f"*{ext}"))
        files = [f for f in files if f.is_file()]
        files.sort()
        return files

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path = self.samples[index]
        label = self.labels[index]

        with Image.open(path) as img:
            if img.mode != "RGB":
                img = img.convert("RGB")
            image = img.copy()

        if self.transform:
            image = self.transform(image)

        return image, label


def build_transforms(image_size: int, is_train: bool) -> transforms.Compose:
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(degrees=15),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.05)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def build_dataloaders(
    train_dir: Path,
    val_dir: Path,
    image_size: int = 512,
    batch_size: int = 8,
    num_workers: int = 4,
    shuffle_train: bool = True,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    train_tfms = build_transforms(image_size=image_size, is_train=True)
    val_tfms = build_transforms(image_size=image_size, is_train=False)

    train_ds = CellDataset(Path(train_dir), transform=train_tfms)
    class_names = train_ds.class_names
    val_ds = CellDataset(Path(val_dir), transform=val_tfms, class_names=class_names)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, class_names
