"""python -m pcbdefect run | inspect"""
import argparse
import csv
from pathlib import Path

import cv2
import torch

from . import CLASSES
from .cnn import DefectNet
from .data import read_copper
from .pipeline import detect_cnn, prepare
from .plots import draw

MODEL = Path(__file__).resolve().parent.parent / "results" / "model.pt"


def load_model(path=MODEL):
    saved = torch.load(path, weights_only=True)
    model = DefectNet()
    model.load_state_dict(saved["state"])
    return model.eval(), saved["threshold"]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pcbdefect")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="tune, train, evaluate and plot")
    r.add_argument("--data", required=True, help="path to the DeepPCB repository")
    r.add_argument("--out", default="results")
    r.add_argument("--epochs", type=int, default=12)
    r.add_argument("--seeds", type=int, default=3)
    r.add_argument("--limit", type=int, help="use roughly this many pairs per split (smoke test)")
    i = sub.add_parser("inspect", help="find the defects on one board")
    i.add_argument("template"); i.add_argument("test")
    i.add_argument("--out", default="defects.png"); i.add_argument("--csv")
    i.add_argument("--model", default=MODEL)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        from .experiment import run
        run(a.data, a.out, a.epochs, a.seeds, a.limit, log=lambda s: print(s, flush=True))
        return
    template, test = read_copper(a.template), read_copper(a.test)
    if template.shape != test.shape:
        ap.error("template and test image must have the same size")
    model, threshold = load_model(a.model)
    boxes, labels, scores = detect_cnn(prepare(template, test), model)
    keep = scores >= threshold
    rows = [[*b.astype(int).tolist(), CLASSES[k], round(float(s), 3)]
            for b, k, s in zip(boxes[keep], labels[keep], scores[keep])]
    cv2.imwrite(str(a.out), draw(test, boxes[keep], labels[keep])[..., ::-1])
    for row in rows:
        print(*row)
    print(f"{len(rows)} defects -> {a.out}")
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            csv.writer(fh).writerows([["x1", "y1", "x2", "y2", "class", "score"], *rows])


if __name__ == "__main__":
    main()
