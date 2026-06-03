from pathlib import Path
from PIL import Image
import yaml
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class YOLOClassificationProxyDataset(Dataset):
    '''
    Converts YOLO detection labels into image-level classification labels.
    If an image has multiple objects, the first label is used.
    For full object detection, integrate YOLO heads separately.
    '''

    def __init__(self, root_dir, split="train", image_size=224):
        self.root_dir = Path(root_dir)
        self.split = split
        self.image_dir = self.root_dir / split / "images"
        self.label_dir = self.root_dir / split / "labels"

        self.image_paths = sorted(list(self.image_dir.glob("*.jpg")) + list(self.image_dir.glob("*.png")) + list(self.image_dir.glob("*.jpeg")))

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.image_paths)

    def _read_label(self, image_path):
        label_path = self.label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            return 0

        lines = label_path.read_text().strip().splitlines()
        if not lines:
            return 0

        first = lines[0].split()
        return int(float(first[0]))

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        label = self._read_label(img_path)
        return self.transform(image), torch.tensor(label, dtype=torch.long)

def create_dataloaders(dataset_path, image_size=224, batch_size=16):
    loaders = {}
    for split in ["train", "valid", "test"]:
        ds = YOLOClassificationProxyDataset(dataset_path, split=split, image_size=image_size)
        shuffle = split == "train"
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)
    return loaders

def read_class_names(dataset_path):
    yaml_path = Path(dataset_path) / "military_dataset.yaml"
    if not yaml_path.exists():
        return [f"class_{i}" for i in range(12)]

    data = yaml.safe_load(yaml_path.read_text())
    names = data.get("names", None)

    if isinstance(names, dict):
        return [names[i] for i in sorted(names.keys())]
    if isinstance(names, list):
        return names

    return [f"class_{i}" for i in range(12)]
