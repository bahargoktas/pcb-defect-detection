"""README figures."""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import CLASSES
from .metrics import match

NAMES = {"xor": "Plain XOR + rules", "xor_tolerant": "Edge tolerance only", "xor_affine": "Registration only",
         "rules_rigid": "Tolerance + rigid registration", "rules": "Tolerance + affine registration",
         "cnn": "… + CNN", "cnn_rules": "… + CNN + rule vote"}
# This DeepPCB test image was saved with its annotation drawn into the pixels.
LABELS_BAKED_IN = {"44000020"}
BLUE, ORANGE, GREY, GREEN = "#2a6f97", "#d9822b", "#8a949b", "#3a8f5c"
PALETTE = {"open": (214, 69, 65), "short": (41, 98, 168), "mousebite": (217, 130, 43),
           "spur": (58, 143, 92), "copper": (128, 80, 160), "pin-hole": (0, 150, 160)}


def draw(test, boxes, labels, scale=1):
    img = np.where(test[..., None], np.uint8(70), np.uint8(255)).repeat(3, 2)
    for b, k in zip(np.asarray(boxes).astype(int), labels):
        name = CLASSES[k]
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), PALETTE[name], 2)
        y = int(b[1]) - 5 if b[1] > 18 else int(b[3]) + 15
        x = min(int(b[0]), test.shape[1] - 9 * len(name))
        cv2.putText(img, name, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(img, name, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, PALETTE[name], 1, cv2.LINE_AA)
    return img


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def make_figures(m, test, dets, thresholds, out):
    plt.rcParams.update({"font.size": 11, "figure.dpi": 130, "savefig.bbox": "tight"})
    keys = list(NAMES)
    f1 = [m["test"][k]["all"]["f1"] for k in keys]
    ci = np.array([m["test"][k]["all"]["f1_ci95"] for k in keys]).T
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(range(len(keys)), f1, color=[GREY] * 4 + [BLUE] + [GREY] + [ORANGE],
            xerr=np.abs(ci - f1), error_kw={"ecolor": "#333", "capsize": 3})
    for i, v in enumerate(f1):
        ax.text(ci[1, i] + 0.01, i, f"{v:.3f}", va="center")
    ax.set_yticks(range(len(keys)), [NAMES[k] for k in keys]); ax.invert_yaxis()
    ax.set_xlim(0, 1.12); ax.set_xlabel("Test F1 (IoU > 0.33, 95% CI)"); _clean(ax)
    fig.savefig(out / "ablation.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, (key, label) in zip(axes, (("shift_px", "Extra template shift (px)"), ("angle_deg", "Extra template rotation (°)"))):
        x = [float(v) for v in m["misalignment"][key]]
        for name, c in (("xor", GREY), ("rules", BLUE), ("cnn_rules", ORANGE)):
            ax.plot(x, [r[name] for r in m["misalignment"][key].values()], "o-", color=c, label=NAMES[name].replace("… +", "Affine +"))
        ax.set_xlabel(label); ax.set_ylim(0, 1.02); _clean(ax)
    axes[0].set_ylabel("Test F1"); axes[1].legend(frameon=False, fontsize=9, loc="center right")
    fig.savefig(out / "misalignment.png"); plt.close(fig)

    c = np.array(m["confusion"])
    fig, ax = plt.subplots(figsize=(5.6, 4.9))
    shown = c.astype(float); shown[0, 0] = np.nan
    ax.imshow(shown / np.maximum(c.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
    for i in range(7):
        for j in range(7):
            if i or j:
                ax.text(j, i, c[i, j], ha="center", va="center", color="white" if i and c[i, j] > 0.5 * c[i].sum() else "#333", fontsize=9)
    ax.set_xticks(range(7), ["missed", *CLASSES[1:]], rotation=40, ha="right")
    ax.set_yticks(range(7), ["false alarm", *CLASSES[1:]])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Annotated")
    fig.savefig(out / "confusion.png"); plt.close(fig)

    # one busy board: plain XOR vs the final pipeline vs the annotation
    def keep(name, i):
        b, l, s = dets[name][i]; k = s >= thresholds[name]
        return b[k], l[k], s[k]
    n_xor = [len(keep("xor", i)[0]) for i in range(len(test))]
    ok = [i for i, p in enumerate(test) if len(p.boxes) >= 5 and p.name not in LABELS_BAKED_IN]
    order = sorted(ok or range(len(test)), key=lambda i: n_xor[i])
    i = order[int(0.9 * (len(order) - 1))]
    p = test[i]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7))
    for ax, (title, b, l) in zip(axes, (("Annotation", p.boxes, p.labels), ("Plain XOR + rules", *keep("xor", i)[:2]),
                                        ("Final pipeline", *keep("cnn_rules", i)[:2]))):
        ax.imshow(draw(p.test, b, l)); ax.set_title(f"{title}: {len(b)} boxes"); ax.axis("off")
    fig.savefig(out / "example.png"); plt.close(fig)

    # the boards with the most mistakes
    err = []
    for i, p in enumerate(test):
        b, l, s = keep("cnn_rules", i)
        tp = match(b, l, s, p.boxes, p.labels).sum()
        err.append(len(b) + len(p.boxes) - 2 * tp)
    worst = np.argsort(-np.array(err), kind="stable")[:3]
    fig, axes = plt.subplots(2, len(worst), figsize=(4.4 * len(worst), 9), squeeze=False)
    for c_, i in enumerate(worst):
        p = test[i]
        axes[0, c_].imshow(draw(p.test, p.boxes, p.labels)); axes[0, c_].set_title(f"{p.name}: annotation")
        axes[1, c_].imshow(draw(p.test, *keep("cnn_rules", i)[:2])); axes[1, c_].set_title(f"prediction, {err[i]} errors")
    for ax in axes.flat:
        ax.axis("off")
    fig.savefig(out / "failures.png"); plt.close(fig)
