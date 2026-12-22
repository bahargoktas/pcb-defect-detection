"""Small CNN that names each candidate, or rejects it as background."""
import cv2
import numpy as np
import torch
from torch import nn

from .metrics import IOU, iou_matrix

SIZE = 48


def crop(template, test, cand, size=SIZE, context=72):
    """2-channel patch (test, template) centred on the candidate."""
    x1, y1, x2, y2 = cand.tight
    side = int(max(context, 1.4 * max(x2 - x1, y2 - y1)))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    s = size / side
    warp = np.array([[s, 0, size / 2 - s * cx], [0, s, size / 2 - s * cy]], np.float32)
    r = side // 2 + 2
    h, w = test.shape
    ax, ay = max(int(cx) - r, 0), max(int(cy) - r, 0)
    bx, by = min(int(cx) + r + 1, w), min(int(cy) + r + 1, h)
    warp[:, 2] += warp[:, :2] @ np.array([ax, ay], np.float32)
    k = 1 / s / 2.5
    out = []
    for m in (test, template):
        sub = cv2.GaussianBlur(m[ay:by, ax:bx].astype(np.float32), (0, 0), max(k, 0.3))
        out.append(cv2.warpAffine(sub, warp, (size, size), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE))
    return (np.stack(out) * 255).astype(np.uint8)


def targets(cands, pair):
    """Label of the best-overlapping defect, 0 (background) if none passes the IoU rule."""
    if not cands:
        return np.zeros(0, int)
    if not len(pair.boxes):
        return np.zeros(len(cands), int)
    iou = iou_matrix([c.box for c in cands], pair.boxes)
    best = iou.argmax(1)
    return np.where(iou.max(1) > IOU, pair.labels[best], 0)


class DefectNet(nn.Module):
    """Three conv blocks; the topology rule's vote can join the image features at the head."""

    def __init__(self, width=16, classes=7, use_rule=True):
        super().__init__()
        self.use_rule = use_rule
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.features = nn.Sequential(block(2, width), block(width, 2 * width), block(2 * width, 4 * width))
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Dropout(0.3))
        self.head = nn.Linear(16 * width + classes * use_rule, classes)

    def forward(self, x, rule):
        f = self.pool(self.features(x))
        if self.use_rule:
            f = torch.cat([f, nn.functional.one_hot(rule, 7).to(f.dtype)], 1)
        return self.head(f)


def _prepare(x, rule):
    return torch.from_numpy(x).float().div_(255).sub_(0.5), torch.from_numpy(np.asarray(rule)).long()


def augment(x):
    """Random flip / 90 degree turn of the batch, then a small random shift."""
    k = int(torch.randint(4, (1,)))
    x = torch.rot90(x, k, (2, 3))
    if torch.rand(1) < 0.5:
        x = x.flip(3)
    dx, dy = (int(v) for v in torch.randint(-3, 4, (2,)))
    pad = nn.functional.pad(x, (3, 3, 3, 3), mode="replicate")
    return pad[:, :, 3 + dy:3 + dy + x.shape[2], 3 + dx:3 + dx + x.shape[3]]


def train(x, rule, y, epochs=12, seed=0, use_rule=True, width=16, batch=64, lr=3e-3, log=None):
    torch.manual_seed(seed)
    model = DefectNet(width, use_rule=use_rule)
    (data, rule), target = _prepare(x, rule), torch.from_numpy(np.asarray(y)).long()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    steps = epochs * int(np.ceil(len(data) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(data)).split(batch):
            if len(idx) < 2:
                sched.step(); continue
            loss = loss_fn(model(augment(data[idx]), rule[idx]), target[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            total += loss.item() * len(idx)
        if log:
            log(epoch + 1, total / len(data))
    return model.eval()


@torch.inference_mode()
def predict(model, x, rule, batch=512):
    """Class probabilities, column 0 = background."""
    if not len(x):
        return np.zeros((0, 7), np.float32)
    data, rule = _prepare(x, rule)
    return torch.cat([model(b, r).softmax(1) for b, r in zip(data.split(batch), rule.split(batch))]).numpy()
