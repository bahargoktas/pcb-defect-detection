"""Tune on held-out board groups, refit on the full training list, score the official test list."""
import csv
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import torch

from . import CLASSES, cnn, metrics
from .data import load_split
from .pipeline import LOOSE, detect_cnn, detect_rules, prepare
from .propose import PLAIN_XOR, register, warp_copper

VAL_GROUPS = ("group92000", "group50600", "group44000")
XOR = replace(PLAIN_XOR, min_area=6)
# name -> (registration, candidate parameters)
RULE_METHODS = {
    "xor": ("none", XOR),
    "xor_tolerant": ("none", LOOSE),
    "xor_affine": ("affine", XOR),
    "rules_rigid": ("rigid", LOOSE),
    "rules": ("affine", LOOSE),
}
CNN_METHODS = {"cnn": False, "cnn_rules": True}  # name -> does the CNN see the rule's vote
AREA_GRID = (6, 9, 12, 16, 20, 25, 30, 35, 45, 60)
PROB_GRID = tuple(round(float(v), 2) for v in np.arange(0.2, 0.81, 0.05))
SHIFTS = (0, 1, 2, 4, 8, 12)
ANGLES = (0, 0.25, 0.5, 1, 2)


def _prep(args, registration, params, crops):
    cv2.setNumThreads(1)
    return prepare(*args, registration=registration, params=params, crops=crops)


def prepare_all(pairs, registration="affine", params=LOOSE, crops=False, templates=None, workers=2):
    templates = templates or [p.template for p in pairs]
    fn = partial(_prep, registration=registration, params=params, crops=crops)
    # spawn, not fork: forking after PyTorch has started its threads can deadlock
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        return list(pool.map(fn, zip(templates, (p.test for p in pairs)), chunksize=8))


def stack(preps, pairs):
    x = np.concatenate([p.crops for p in preps])
    rule = np.concatenate([p.rule for p in preps])
    y = np.concatenate([cnn.targets(p.cands, q) for p, q in zip(preps, pairs)])
    return x, rule, y


def best_threshold(dets, pairs, grid):
    f1 = [metrics.evaluate(dets, pairs, t, n_boot=0)["f1"] for t in grid]
    i = int(np.argmax(f1))
    return grid[i], f1[i]


def disturb(template, rng, shift=0.0, angle=0.0):
    """Move the template by `shift` px in a random direction and turn it by +-angle degrees."""
    phi, sign = rng.uniform(0, 2 * np.pi), rng.choice([-1, 1])
    h, w = template.shape
    warp = cv2.getRotationMatrix2D((w / 2, h / 2), sign * angle, 1.0)
    warp[:, 2] += shift * np.cos(phi), shift * np.sin(phi)
    return warp_copper(template, warp)


def timing(pairs, model, threads=1):
    cv2.setNumThreads(threads); torch.set_num_threads(threads)
    a = b = 0.0
    for p in pairs:
        t0 = time.perf_counter(); prep = prepare(p.template, p.test)
        t1 = time.perf_counter(); detect_cnn(prep, model)
        a += t1 - t0; b += time.perf_counter() - t1
    return {"register_and_propose_ms": 1000 * a / len(pairs), "cnn_ms": 1000 * b / len(pairs)}


def run(data, out="results", epochs=12, seeds=3, limit=None, log=print):
    out = Path(out); (out / "figures").mkdir(parents=True, exist_ok=True)
    train, test = load_split(data, "trainval"), load_split(data, "test")
    if limit:
        train, test = train[::max(len(train) // limit, 1)], test[::max(len(test) // limit, 1)]
    is_val = np.array([p.group in VAL_GROUPS for p in train])
    if is_val.all() or not is_val.any():  # tiny subsets
        is_val = np.arange(len(train)) % 4 == 0
    pick = lambda items, mask: [v for v, m in zip(items, mask) if m]
    val = pick(train, is_val)
    seen = {p.group for p in train}
    unseen = np.array([p.group not in seen for p in test])
    log(f"{len(train)} training pairs ({len(val)} validation), {len(test)} test pairs, "
        f"{int(unseen.sum())} from unseen board groups")

    # 1. thresholds on the validation boards
    thresholds, val_f1 = {}, {}
    for name, (reg, params) in RULE_METHODS.items():
        dets = [detect_rules(p) for p in prepare_all(val, reg, params)]
        thresholds[name], val_f1[name] = best_threshold(dets, val, AREA_GRID)
        log(f"val {name}: area >= {thresholds[name]}, F1 {val_f1[name]:.4f}")
    preps = prepare_all(train, crops=True)
    fit = stack(pick(preps, ~is_val), pick(train, ~is_val))
    for name, use_rule in CNN_METHODS.items():
        model = cnn.train(*fit, epochs=epochs, seed=0, use_rule=use_rule)
        dets = [detect_cnn(p, model) for p in pick(preps, is_val)]
        thresholds[name], val_f1[name] = best_threshold(dets, val, PROB_GRID)
        log(f"val {name}: p >= {thresholds[name]}, F1 {val_f1[name]:.4f}")

    # 2. refit on all training pairs, score the test list once
    results, dets_out = {}, {}

    def score(name, dets):
        results.setdefault(name, []).append({
            "all": metrics.evaluate(dets, test, thresholds[name]),
            **{key: metrics.evaluate(pick(dets, m), pick(test, m), thresholds[name])
               for key, m in (("seen_boards", ~unseen), ("unseen_boards", unseen)) if m.any()}})
        r = results[name][-1]["all"]
        log(f"test {name}: F1 {r['f1']:.4f}  mAP {r['map']:.4f}  P {r['precision']:.4f}  R {r['recall']:.4f}")

    for name, (reg, params) in RULE_METHODS.items():
        dets_out[name] = [detect_rules(p) for p in prepare_all(test, reg, params)]
        score(name, dets_out[name])
    fit = stack(preps, train)
    test_preps = prepare_all(test, crops=True)
    final = None
    for name, use_rule in CNN_METHODS.items():
        for seed in range(seeds):
            model = cnn.train(*fit, epochs=epochs, seed=seed, use_rule=use_rule)
            dets = [detect_cnn(p, model) for p in test_preps]
            score(name, dets)
            if seed == 0:
                dets_out[name] = dets
                if use_rule:
                    final = model
    torch.save({"state": final.state_dict(), "threshold": thresholds["cnn_rules"]}, out / "model.pt")

    # 3. extra template misalignment, applied to the test pairs
    stress = {"shift_px": {}, "angle_deg": {}}
    for key, levels in (("shift_px", SHIFTS), ("angle_deg", ANGLES)):
        for level in levels:
            rng = np.random.default_rng(1234)
            moved = [disturb(p.template, rng, **{key.split("_")[0]: level}) for p in test]
            row = {}
            for name in ("xor", "rules"):
                reg, params = RULE_METHODS[name]
                dets = [detect_rules(p) for p in prepare_all(test, reg, params, templates=moved)]
                row[name] = metrics.evaluate(dets, test, thresholds[name], n_boot=0)["f1"]
            dets = [detect_cnn(p, final) for p in prepare_all(test, crops=True, templates=moved)]
            row["cnn_rules"] = metrics.evaluate(dets, test, thresholds["cnn_rules"], n_boot=0)["f1"]
            stress[key][str(level)] = row
            log(f"stress {key}={level}: " + "  ".join(f"{k} {v:.4f}" for k, v in row.items()))

    # 4. where do the final model's errors come from
    confusion = np.zeros((7, 7), int)
    for prep, dets, pair in zip(test_preps, dets_out["cnn_rules"], test):
        keep = dets[2] >= thresholds["cnn_rules"]
        b, l, s = dets[0][keep], dets[1][keep], dets[2][keep]
        iou = metrics.iou_matrix(b, pair.boxes)
        used = np.zeros(len(b), bool)
        for j, k in enumerate(pair.labels):
            col = np.where(used, 0, iou[:, j]) if len(b) else np.zeros(0)
            if len(col) and col.max() > metrics.IOU:
                i = int(col.argmax()); used[i] = True; confusion[k, l[i]] += 1
            else:
                confusion[k, 0] += 1
        for k in l[~used]:
            confusion[0, k] += 1

    residual = {}
    for reg in ("none", "rigid", "affine"):
        sample = train[::max(len(train) // 100, 1)]
        residual[reg] = float(np.median([(register(p.template, p.test, reg) != p.test).sum() for p in sample]))
    summary = {
        "data": {"train_pairs": len(train), "val_pairs": len(val), "test_pairs": len(test),
                 "test_pairs_unseen_boards": int(unseen.sum()),
                 "test_groups": dict(Counter(p.group for p in test)),
                 "train_groups": dict(Counter(p.group for p in train))},
        "settings": {"epochs": epochs, "seeds": seeds, "candidates": LOOSE.to_dict(), "iou": metrics.IOU,
                     "thresholds": thresholds, "val_f1": val_f1,
                     "cnn_parameters": sum(p.numel() for p in final.parameters())},
        "median_differing_pixels": residual,
        "test": {k: v[0] for k, v in results.items()},
        "test_seeds": {k: {m: [r["all"][m] for r in v] for m in ("f1", "map")}
                       for k, v in results.items() if k in CNN_METHODS},
        "misalignment": stress, "confusion": confusion.tolist(), "classes": CLASSES,
        "timing_single_thread": timing(test[:60], final),
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, default=lambda v: v.item()))
    with open(out / "detections.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "x1", "y1", "x2", "y2", "class", "score"])
        for (b, l, s), pair in zip(dets_out["cnn_rules"], test):
            for box, k, p in zip(b, l, s):
                if p >= 0.05:
                    w.writerow([pair.name, *box.astype(int), CLASSES[k], f"{p:.4f}"])
    from .plots import make_figures
    make_figures(summary, test, dets_out, thresholds, out / "figures")
    return summary
