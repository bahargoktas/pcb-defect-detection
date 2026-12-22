"""Template + test board in, labelled defects out."""
from dataclasses import dataclass

import numpy as np

from . import cnn, rules
from .propose import ProposalParams, propose, register

# Candidates start loose (6 changed px). The score threshold, picked on validation
# boards, then decides what is reported.
LOOSE = ProposalParams(min_area=6)


@dataclass
class Prepared:
    """Everything the classifiers need for one board pair."""
    cands: list
    rule: np.ndarray
    crops: np.ndarray = None


def prepare(template, test, registration="affine", params=LOOSE, crops=True):
    template = register(template, test, registration)
    cands = propose(template, test, params)
    rule = np.array([rules.classify(template, test, c) for c in cands], int)
    x = None
    if crops:
        x = np.array([cnn.crop(template, test, c) for c in cands], np.uint8).reshape(-1, 2, cnn.SIZE, cnn.SIZE)
    return Prepared(cands, rule, x)


def boxes(prep):
    return np.array([c.box for c in prep.cands], float).reshape(-1, 4)


def detect_rules(prep):
    """Score = changed pixels, so the threshold is a minimum defect size."""
    return boxes(prep), prep.rule, np.array([c.area for c in prep.cands], float)


def detect_cnn(prep, model):
    prob = cnn.predict(model, prep.crops, prep.rule)[:, 1:]
    return boxes(prep), prob.argmax(1) + 1, prob.max(1)
