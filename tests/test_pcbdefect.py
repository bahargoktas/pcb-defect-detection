import json

import cv2
import numpy as np
import pytest

from pcbdefect import CLASSES, cnn, metrics, rules
from pcbdefect.__main__ import main
from pcbdefect.data import Pair, load_split
from pcbdefect.experiment import disturb
from pcbdefect.pipeline import detect_rules, prepare
from pcbdefect.propose import ProposalParams, propose, register

RNG = np.random.default_rng(0)


def board(size=256):
    """Two horizontal traces, a vertical one and a pad."""
    m = np.zeros((size, size), bool)
    m[60:80, 20:236] = True
    m[110:130, 20:236] = True
    m[150:236, 40:60] = True
    cv2.circle(img := m.astype(np.uint8), (170, 190), 28, 1, -1)
    return img.astype(bool)


def defect(kind):
    """Board with one known defect. Returns the test image and the changed region."""
    t = board()
    x = t.copy()
    region = {
        "open": (slice(56, 84), slice(100, 108)),
        "short": (slice(80, 110), slice(150, 156)),
        "mousebite": (slice(60, 67), slice(180, 190)),
        "spur": (slice(130, 138), slice(90, 98)),
        "copper": (slice(20, 28), slice(120, 128)),
        "pin-hole": (slice(186, 193), slice(166, 173)),
    }[kind]
    x[region] = kind in ("short", "spur", "copper")
    ys, xs = np.nonzero(x != t)
    return t, x, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)


@pytest.mark.parametrize("kind", CLASSES[1:])
def test_each_defect_is_found_and_named(kind):
    t, x, tight = defect(kind)
    cands = propose(t, x)
    assert len(cands) == 1
    assert np.abs(np.array(cands[0].tight) - tight).max() <= 1
    assert CLASSES[rules.classify(t, x, cands[0])] == kind


def test_corner_cut_is_an_open():
    # the cut starts and ends on the same background region but slices a corner off
    t = np.zeros((120, 120), bool); t[30:90, 30:90] = True
    x = t.copy()
    line = cv2.line(np.zeros((120, 120), np.uint8), (24, 60), (60, 24), 1, 4)
    x[line > 0] = False
    cands = propose(t, x)
    assert len(cands) == 1 and CLASSES[rules.classify(t, x, cands[0])] == "open"


def test_identical_boards_give_nothing():
    assert propose(board(), board()) == []


def test_edge_jitter_is_tolerated():
    t = board()
    jitter = np.roll(t, 1, axis=0)
    assert propose(t, jitter, ProposalParams(tolerance=1)) == []
    assert propose(t, jitter, ProposalParams(tolerance=0, open_size=1)) != []


def test_registration_removes_shift_and_rotation():
    t = board()
    moved = disturb(t, np.random.default_rng(3), shift=3, angle=0.8)
    before, after = (moved != t).sum(), (register(moved, t) != t).sum()
    assert after < 0.25 * before


def test_registration_never_hurts():
    t, noise = board(), RNG.random((256, 256)) > 0.5
    for mode in ("rigid", "affine"):
        assert (register(noise, t, mode) != t).sum() <= (noise != t).sum()
        assert register(t, t, mode) is t


def test_iou_and_matching():
    assert metrics.iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10]])[0, 0] == pytest.approx(1)
    assert metrics.iou_matrix([[0, 0, 10, 10]], [[5, 0, 15, 10]])[0, 0] == pytest.approx(1 / 3)
    gt = np.array([[0, 0, 10, 10]], float)
    # two detections on one defect: only the more confident one counts
    assert metrics.match([gt[0], gt[0]], [1, 1], [0.2, 0.9], gt, [1]).tolist() == [False, True]
    assert not metrics.match(gt, [2], [1.0], gt, [1]).any()
    assert metrics.match(gt, [2], [1.0], gt, [1], class_aware=False).all()


def test_average_precision():
    assert metrics.average_precision([1, 1], [0.9, 0.8], 2) == pytest.approx(1)
    assert metrics.average_precision([0, 1], [0.9, 0.8], 1) == pytest.approx(0.5)
    assert metrics.average_precision([1], [0.9], 2) == pytest.approx(0.5)


def test_evaluate_perfect_and_empty():
    pair = Pair("a", "g", None, None, np.array([[0, 0, 10, 10], [20, 20, 40, 40]], float), np.array([1, 5]))
    perfect = metrics.evaluate([(pair.boxes, pair.labels, np.ones(2))], [pair], n_boot=10)
    assert perfect["f1"] == perfect["map"] == perfect["images_all_correct"] == 1
    empty = metrics.evaluate([(np.zeros((0, 4)), [], [])], [pair], n_boot=0)
    assert empty["f1"] == 0 and empty["recall"] == 0


def test_targets_use_the_iou_rule():
    t, x, _ = defect("spur")
    prep = prepare(t, x, "none")
    pair = Pair("a", "g", t, x, np.array([prep.cands[0].box]), np.array([4]))
    assert cnn.targets(prep.cands, pair).tolist() == [4]
    pair.boxes = np.array([[0, 0, 5, 5]], float)
    assert cnn.targets(prep.cands, pair).tolist() == [0]


def test_crops_and_empty_board():
    t, x, _ = defect("copper")
    prep = prepare(t, x)
    assert prep.crops.shape == (1, 2, cnn.SIZE, cnn.SIZE)
    c = cnn.SIZE // 2
    assert prep.crops[0, 0, c, c] > 200 and prep.crops[0, 1, c, c] < 50
    empty = prepare(t, t)
    assert empty.crops.shape[0] == 0 and len(detect_rules(empty)[0]) == 0
    assert cnn.predict(cnn.DefectNet().eval(), empty.crops, empty.rule).shape == (0, 7)


def test_training_is_seeded():
    x = RNG.integers(0, 255, (40, 2, cnn.SIZE, cnn.SIZE), np.uint8)
    y = RNG.integers(0, 7, 40)
    a, b = (cnn.predict(cnn.train(x, y, y, epochs=1, seed=5, width=4), x, y) for _ in range(2))
    np.testing.assert_allclose(a, b, atol=1e-5)
    np.testing.assert_allclose(a.sum(1), 1, atol=1e-5)


@pytest.fixture
def fake_deeppcb(tmp_path):
    """A tiny dataset with the DeepPCB folder layout."""
    root = tmp_path / "DeepPCB" / "PCBData"
    lists = {"trainval": [], "test": []}
    n = 0
    for split, group in (("trainval", "group92000"), ("trainval", "group00041"), ("test", "group00041"), ("test", "group12100")):
        g = group[5:]
        for d in (g, f"{g}_not"):
            (root / group / d).mkdir(parents=True, exist_ok=True)
        for _ in range(4):
            k = 1 + n % 6
            t, x, (x1, y1, x2, y2) = defect(CLASSES[k])
            name = f"{g}{n:03d}"; n += 1
            for tag, m in (("temp", t), ("test", x)):
                cv2.imwrite(str(root / group / g / f"{name}_{tag}.jpg"), np.where(m, 0, 255).astype(np.uint8))
            (root / group / f"{g}_not" / f"{name}.txt").write_text(f"{x1-10} {y1-10} {x2+10} {y2+10} {k}\n")
            lists[split].append(f"{group}/{g}/{name}.jpg {group}/{g}_not/{name}.txt")
    for split, lines in lists.items():
        (root / f"{split}.txt").write_text("\n".join(lines) + "\n")
    return root.parent


def test_full_run_on_fake_data(fake_deeppcb, tmp_path):
    pairs = load_split(fake_deeppcb, "test")
    assert len(pairs) == 8 and pairs[0].template.dtype == bool
    out = tmp_path / "res"
    main(["run", "--data", str(fake_deeppcb), "--out", str(out), "--epochs", "1", "--seeds", "1"])
    m = json.loads((out / "metrics.json").read_text())
    assert m["data"]["test_pairs_unseen_boards"] == 4
    assert m["test"]["rules"]["all"]["f1"] == 1
    assert (out / "figures" / "ablation.png").exists()

    board_dir = fake_deeppcb / "PCBData" / "group00041" / "00041"
    stem = sorted(board_dir.glob("*_temp.jpg"))[0].as_posix().replace("_temp.jpg", "")
    main(["inspect", f"{stem}_temp.jpg", f"{stem}_test.jpg", "--model", str(out / "model.pt"),
          "--out", str(tmp_path / "o.png"), "--csv", str(tmp_path / "o.csv")])
    assert (tmp_path / "o.png").exists() and (tmp_path / "o.csv").exists()
