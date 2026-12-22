"""Topology rules: what does the change touch?

Copper was added   -> touches 0 / 1 / 2+ copper regions     -> copper / spur / short
Copper was removed -> touches 0 / 1 / 2+ background regions -> pin-hole / mousebite / open

One exception: a cut can start and end on the same background region and still
slice a piece of copper off (a scratch across a corner). So a removal that leaves
two or more separate copper pieces around it is also an open.

Regions are counted in a local window, so two parts of one long trace that enter
the window separately count as two.
"""
import cv2
import numpy as np

ADDED = {0: 5, 1: 4, 2: 2}
REMOVED = {0: 6, 1: 3, 2: 1}


def _touched(region, near, min_pixels):
    """How many separate regions reach at least min_pixels into the zone `near`."""
    _, labels = cv2.connectedComponents(region.astype(np.uint8), connectivity=4)
    ids, counts = np.unique(labels[near], return_counts=True)
    return int(((ids > 0) & (counts >= min_pixels)).sum())


def classify(template, test, cand, pad=6, touch=3, min_piece=16):
    x1, y1, x2, y2 = cand.tight
    h, w = template.shape
    wx1, wy1, wx2, wy2 = max(x1 - pad, 0), max(y1 - pad, 0), min(x2 + pad, w), min(y2 + pad, h)
    blob = np.zeros((wy2 - wy1, wx2 - wx1), np.uint8)
    blob[y1 - wy1:y2 - wy1, x1 - wx1:x2 - wx1] = cand.mask
    old, new = template[wy1:wy2, wx1:wx2], test[wy1:wy2, wx1:wx2]
    near = cv2.dilate(blob, np.ones((touch, touch), np.uint8)) > 0
    if new[blob > 0].mean() > 0.5:
        return ADDED[min(_touched(old, near, 2), 2)]
    kind = REMOVED[min(_touched(~old, near, 2), 2)]
    if kind == 3 and _touched(new, near, min_piece) >= 2:
        kind = 1
    return kind
