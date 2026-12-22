"""Register the template to the test board, then find candidate defects."""
from dataclasses import asdict, dataclass

import cv2
import numpy as np

REGISTRATIONS = ("none", "rigid", "affine")


@dataclass(frozen=True)
class ProposalParams:
    tolerance: int = 1    # px an edge may move without counting as a change (0 = plain XOR)
    open_size: int = 2    # morphological opening of the change mask
    merge: int = 7        # dilation that joins fragments of one defect
    min_area: int = 12    # changed pixels a candidate must contain
    margin: int = 10      # annotators' padding around the defect

    def to_dict(self):
        return asdict(self)


# The textbook recipe: subtract, clean up with an opening, take the blobs.
PLAIN_XOR = ProposalParams(tolerance=0, open_size=3, merge=7, min_area=12)


@dataclass
class Candidate:
    tight: tuple        # x1, y1, x2, y2 of the changed pixels
    box: np.ndarray     # tight box plus the annotation margin
    mask: np.ndarray    # changed pixels inside the tight box
    area: int


def warp_copper(mask, warp):
    """warp maps output coordinates to input coordinates."""
    out = cv2.warpAffine(mask.astype(np.float32), np.asarray(warp, np.float32), mask.shape[::-1],
                         flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return out > 0.5


def register(template, test, mode="affine", sigmas=(4.0, 2.0)):
    """Warp the template onto the test board, so detections stay in test coordinates.

    ECC alignment is tried at two blur levels. A warp is kept only if it lowers the
    number of differing pixels, so registration can never make the pair worse.
    """
    if mode == "none":
        return template
    motion = {"rigid": cv2.MOTION_EUCLIDEAN, "affine": cv2.MOTION_AFFINE}[mode]
    best, best_diff = template, int((template != test).sum())
    stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
    for sigma in sigmas:
        a, b = (cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma) for m in (test, template))
        try:
            _, warp = cv2.findTransformECC(a, b, np.eye(2, 3, dtype=np.float32), motion, stop, None, 5)
        except cv2.error:  # ECC did not converge
            continue
        moved = warp_copper(template, warp)
        diff = int((moved != test).sum())
        if diff < best_diff:
            best, best_diff = moved, diff
    return best


def change_mask(template, test, p):
    """Pixels that changed, ignoring edges that only moved by `tolerance` px."""
    a, b = template.astype(np.uint8), test.astype(np.uint8)
    out = np.zeros_like(a)
    for new, old in ((b, a), (1 - b, 1 - a)):  # added copper, removed copper
        full = new & (1 - old)
        seed = full
        if p.tolerance:
            seed = new & (1 - cv2.dilate(old, np.ones((2 * p.tolerance + 1,) * 2, np.uint8)))
        if p.open_size > 1:
            seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, np.ones((p.open_size,) * 2, np.uint8))
        if p.tolerance:  # grow the surviving seeds back to their real outline
            seed = cv2.dilate(seed, np.ones((2 * p.tolerance + 3,) * 2, np.uint8)) & full
        out |= seed
    return out


def propose(template, test, p=ProposalParams()):
    diff = change_mask(template, test, p)
    joined = cv2.dilate(diff, np.ones((p.merge,) * 2, np.uint8)) if p.merge > 1 else diff
    n, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    h, w = diff.shape
    out = []
    for i in range(1, n):
        x, y, bw, bh = stats[i, :4]
        part = (labels[y:y + bh, x:x + bw] == i) & (diff[y:y + bh, x:x + bw] > 0)
        area = int(part.sum())
        if area < max(p.min_area, 1):
            continue
        ys, xs = np.nonzero(part)
        x1, x2, y1, y2 = x + xs.min(), x + xs.max() + 1, y + ys.min(), y + ys.max() + 1
        box = np.array([max(x1 - p.margin, 0), max(y1 - p.margin, 0),
                        min(x2 + p.margin, w), min(y2 + p.margin, h)], float)
        mask = part[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        out.append(Candidate((int(x1), int(y1), int(x2), int(y2)), box, mask, area))
    return out
