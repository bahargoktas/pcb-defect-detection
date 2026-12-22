"""DeepPCB loader. Copper is dark in the images; it is returned as True."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Pair:
    name: str
    group: str
    template: np.ndarray  # bool, True = copper
    test: np.ndarray      # bool, True = copper
    boxes: np.ndarray     # (n, 4) x1, y1, x2, y2
    labels: np.ndarray    # (n,) 1..6


def read_copper(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img < 128


def load_split(root, split):
    """split is 'trainval' or 'test' (the official DeepPCB lists)."""
    root = Path(root)
    if (root / "PCBData").is_dir():
        root = root / "PCBData"
    pairs = []
    for line in (root / f"{split}.txt").read_text().splitlines():
        if not line.strip():
            continue
        image, label = line.split()
        stem = root / image[: -len(".jpg")]
        ann = np.loadtxt(root / label, dtype=int, ndmin=2)
        ann = ann.reshape(-1, 5)
        pairs.append(Pair(
            name=stem.name,
            group=image.split("/")[0],
            template=read_copper(f"{stem}_temp.jpg"),
            test=read_copper(f"{stem}_test.jpg"),
            boxes=ann[:, :4].astype(float),
            labels=ann[:, 4],
        ))
    return pairs
