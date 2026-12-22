"""DeepPCB evaluation: a detection is correct at IoU > 0.33 with the right class."""
import numpy as np

IOU = 0.33


def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda m: (m[:, 2] - m[:, 0]) * (m[:, 3] - m[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def match(boxes, labels, scores, gt_boxes, gt_labels, class_aware=True):
    """Greedy one-to-one matching by score. Returns a true-positive flag per detection."""
    tp = np.zeros(len(boxes), bool)
    if not len(boxes) or not len(gt_boxes):
        return tp
    iou = iou_matrix(boxes, gt_boxes)
    if class_aware:
        iou = np.where(np.asarray(labels)[:, None] == np.asarray(gt_labels)[None], iou, 0)
    free = np.ones(len(gt_boxes), bool)
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        j = int(np.argmax(np.where(free, iou[i], -1)))
        if free[j] and iou[i, j] > IOU:
            tp[i], free[j] = True, False
    return tp


def prf(tp, n_det, n_gt):
    p = tp / n_det if n_det else 0.0
    r = tp / n_gt if n_gt else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def average_precision(tp, scores, n_gt):
    """Area under the interpolated precision-recall curve."""
    if not n_gt or not len(tp):
        return 0.0
    order = np.argsort(-np.asarray(scores), kind="stable")
    hits = np.cumsum(np.asarray(tp)[order])
    recall = hits / n_gt
    precision = np.maximum.accumulate((hits / np.arange(1, len(hits) + 1))[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate([[0], recall])) * precision))


def evaluate(dets, pairs, threshold=0.0, n_boot=1000, seed=0):
    """dets: one (boxes, labels, scores) tuple per pair."""
    rows, pool = [], {k: ([], [], 0) for k in range(1, 7)}
    per_class = np.zeros((7, 3))
    for (boxes, labels, scores), pair in zip(dets, pairs):
        labels, scores = np.asarray(labels, int), np.asarray(scores, float)
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        tp_all = match(boxes, labels, scores, pair.boxes, pair.labels)
        keep = scores >= threshold
        tp = match(boxes[keep], labels[keep], scores[keep], pair.boxes, pair.labels)
        loc = match(boxes[keep], labels[keep], scores[keep], pair.boxes, pair.labels, False)
        rows.append((tp.sum(), keep.sum(), len(pair.boxes), loc.sum()))
        for k in range(1, 7):
            t, s, n = pool[k]
            t.extend(tp_all[labels == k]); s.extend(scores[labels == k])
            pool[k] = (t, s, n + int((pair.labels == k).sum()))
            per_class[k] += tp[labels[keep] == k].sum(), (labels[keep] == k).sum(), (pair.labels == k).sum()
    rows = np.array(rows, float).reshape(-1, 4)
    p, r, f = prf(*rows[:, :3].sum(0))
    rng = np.random.default_rng(seed)
    boot = [prf(*rows[rng.integers(0, len(rows), len(rows)), :3].sum(0))[2] for _ in range(n_boot)]
    ap = {k: average_precision(*pool[k]) for k in range(1, 7) if pool[k][2]}
    return {
        "images": len(rows), "defects": int(rows[:, 2].sum()), "detections": int(rows[:, 1].sum()),
        "precision": p, "recall": r, "f1": f,
        "f1_ci95": [float(v) for v in np.percentile(boot, [2.5, 97.5])] if n_boot else None,
        "map": float(np.mean(list(ap.values()))),
        "localization_f1": prf(rows[:, 3].sum(), rows[:, 1].sum(), rows[:, 2].sum())[2],
        "images_all_correct": float(np.mean((rows[:, 0] == rows[:, 1]) & (rows[:, 0] == rows[:, 2]))),
        "per_class": {k: {"ap": ap.get(k, 0.0), "f1": prf(*per_class[k])[2],
                          "precision": prf(*per_class[k])[0], "recall": prf(*per_class[k])[1],
                          "n": int(per_class[k][2])} for k in range(1, 7)},
    }
