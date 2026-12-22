# PCB Defect Detection

Finds and names six kinds of manufacturing defect on bare printed circuit boards by comparing each board with a defect-free template. The pipeline is **image registration → edge-tolerant difference → topology rules → a small CNN (74k parameters)**, and it runs on a CPU. Every step is measured on the 500 official test pairs of [DeepPCB](https://github.com/tangsanli5201/DeepPCB), 332 of which come from board groups that are not in the training list.

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-CPU-red) ![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green) ![tests](https://img.shields.io/badge/tests-pytest-green)

| | Test F1 | Test mAP |
|---|---|---|
| Plain template subtraction + rules | 0.627 | 0.643 |
| Registration + edge tolerance + rules (no learning) | 0.856 | 0.837 |
| **Full pipeline** (mean of 3 training seeds) | **0.960** | **0.978** |

![Example](results/figures/example.png)

*A difficult board. Plain subtraction reports every badly aligned edge as a "mousebite". The final pipeline removes most of these false alarms, but not all.*

## Why this project

Template comparison is the classic way to inspect a bare board: subtract the good board from the tested one, and whatever remains is a defect. In practice most of what remains is not a defect. It is edges that sit one or two pixels away from where they should be. This project asks:

1. How much of the error comes from **alignment**, and how much from **naming** the defect?
2. How far do simple **rules** go before a CNN is needed?
3. Does the result hold on **boards that were never in training**?
4. What happens when the camera or board is **shifted or rotated**?

## Data

DeepPCB has 1,500 pairs of 640 × 640 binary images (about 48 px per mm): a clean template and a tested board. Defects are annotated with a box and one of six classes. According to its authors, many of the defects were added artificially, following real defect patterns.

| Copper was… | touches nothing | touches one region | connects or cuts |
|---|---|---|---|
| **added** | spurious copper | spur | short |
| **removed** | pin-hole | mousebite | open |

The official lists are used: 1,000 training pairs and 500 test pairs (3,140 defects). The training list covers 7 board groups. The test list covers 11, and **4 of them (332 pairs) never appear in training**, so results are also reported separately for those.

The dataset is for research use and is not included here.

## Method

1. **Registration.** The template is warped onto the test board with an affine ECC alignment at two blur levels. A warp is kept only if it lowers the number of differing pixels, so this step cannot make a pair worse by that measure.
2. **Edge-tolerant difference.** A pixel counts as a change only if it is more than 1 px away from existing copper (or background). The surviving seeds are then grown back to their real outline, so small defects keep their shape.
3. **Topology rules.** The table above, written as code: count how many copper or background regions the change touches in a local window. One extra rule handles cuts across a corner, which start and end on the same background region but still slice off copper.
4. **CNN.** A 48 × 48 patch of the board and the same patch of the template go through three convolution blocks. The rule's answer is added as an input to the last layer. The network names the defect or rejects the candidate as background.

### Protocol

- **Validation boards:** all 211 training pairs from three board groups. The score threshold of every method is chosen there. The rules were also refined by looking at training-list images only.
- **Then** the CNN is retrained on all 1,000 training pairs with three seeds, and the test list is scored.
- **Metric:** DeepPCB's own rule. A detection is correct if the class is right and IoU > 0.33. The F1 of the final model was cross-checked with DeepPCB's evaluation script (ported to Python 3) and matches: 0.9521 for seed 0.

## Results

![Ablation](results/figures/ablation.png)

| Method | Precision | Recall | F1 (95% CI) | mAP |
|---|---|---|---|---|
| Plain XOR + rules | 0.516 | 0.801 | 0.627 (0.590–0.665) | 0.643 |
| + edge tolerance only | 0.528 | 0.880 | 0.660 (0.621–0.698) | 0.671 |
| + affine registration only | 0.789 | 0.817 | 0.803 (0.778–0.827) | 0.802 |
| + tolerance + rigid registration | 0.696 | 0.895 | 0.783 (0.755–0.812) | 0.769 |
| + tolerance + affine registration | 0.782 | 0.946 | 0.856 (0.828–0.884) | 0.837 |
| … + CNN | 0.936 | 0.978 | 0.957 (0.945–0.968) | 0.974 |
| **… + CNN + rule vote** | 0.924 | **0.982** | 0.952 (0.938–0.965) | **0.978** |

CNN rows show seed 0. Over three seeds, F1 is 0.957 / 0.955 / 0.959 for the CNN alone and 0.952 / 0.966 / 0.961 with the rule vote. CIs are bootstrapped over test images.

**1. The "aligned" pairs are not fully aligned.** DeepPCB's pairs were already matched by its authors, yet affine registration cuts the median number of differing pixels from 5,789 to 3,936 (training sample) and raises F1 by 0.18. Shift and rotation alone recover less, which points to small scale or shear differences between template and board.

**2. The rules name defects well. The CNN's main job is rejecting false alarms.** With rules only, recall is already 0.946, but one in five reports is wrong. The CNN raises precision from 0.78 to about 0.93.

**3. The rule vote is not a clear win.** It helped on the validation boards (F1 0.974 vs 0.960). On the test set the mean F1 is 0.960 vs 0.957, which is within the spread between seeds.

**4. It carries over to new boards.** Seed 0 on unseen groups against groups seen in training:

| Final pipeline | Seen board groups (168) | Unseen board groups (332) |
|---|---|---|
| F1 | 0.967 (0.944–0.984) | 0.945 (0.928–0.963) |
| mAP | 0.971 | 0.982 |
| Boards with every defect right and no false alarm | 86% | 78% |

The ranking of detections (mAP) does not suffer, but the fixed threshold lets through more false alarms on unseen boards.

**5. For reference,** DeepPCB's authors report 98.6% mAP and 98.2% F-score with their own deep detector. This pipeline is below that. Its advantage is that each stage can be inspected, and most of it needs no training.

### Per class

| Class | Precision | Recall | AP |
|---|---|---|---|
| Open | 0.936 | 0.982 | 0.965 |
| Short | **0.802** | 0.956 | 0.947 |
| Mousebite | 0.909 | 0.974 | 0.973 |
| Spur | 0.943 | 0.986 | 0.989 |
| Spurious copper | 0.987 | 0.998 | 0.996 |
| Pin-hole | 0.992 | 0.998 | 0.998 |

![Confusion](results/figures/confusion.png)

Defects are almost never confused with each other: 15 of 3,098 located defects get the wrong name. The remaining errors are false alarms (238) and misses (42).

### Misalignment stress test

![Misalignment](results/figures/misalignment.png)

The template is moved further before the pipeline runs. Plain subtraction falls from 0.63 to 0.35 with a 2 px shift. The full pipeline stays at 0.94 with a 4 px shift and at 0.93 with a 1° rotation, and drops to about 0.90 at 12 px or 2°.

### Where it fails

![Failures](results/figures/failures.png)

- **Bundles of thin parallel traces** (left, middle). Registration leaves a small error there, and the gaps between traces are only a few pixels wide, so a leftover edge looks like a short. Shorts also have the lowest precision of the six classes.
- **A flaw in the dataset** (right). Test image `44000020` was saved with its annotation boxes and text drawn into the pixels. The pipeline reports them as defects, 18 errors in one image. It is kept in every score above. Without it, F1 for seed 0 is 0.955 instead of 0.952.

### Speed

On one CPU thread: 110 ms per 640 × 640 pair for registration and candidate search, 8 ms for the CNN.

## Limitations

- **Bare boards only.** No components, solder joints, solder mask or X-ray images. Those need different data.
- **Clean binary input.** DeepPCB images are already thresholded. A real line would need lighting control and binarisation first, and errors there are not measured.
- **Many defects are artificial,** so real defects may look different.
- **A template is required** for every board design.
- **Global registration.** One affine warp cannot correct local stretching of a board. Registering the image in tiles is the natural next step for the trace-bundle failures.
- **The threshold matters.** A real line would set it by the cost of a missed defect against a false alarm.

## How to run

```bash
git clone https://github.com/bahargoktas/pcb-defect-detection.git
cd pcb-defect-detection
pip install -r requirements.txt

# check one board with the committed model
python -m pcbdefect inspect template.jpg test.jpg --out defects.png --csv defects.csv

# reproduce everything (about 1 hour on 2 CPU cores)
git clone https://github.com/tangsanli5201/DeepPCB.git
python -m pcbdefect run --data DeepPCB

pytest -q    # 18 tests, no download needed
```

`run` writes `results/metrics.json` (all numbers above), `detections.csv` (every detection of the final model), `model.pt` and the figures. Data order, initialisation and bootstrap are seeded, but small differences between machines are possible.

## Project structure

```
pcb-defect-detection/
├── pcbdefect/
│   ├── data.py         # DeepPCB loader
│   ├── propose.py      # registration, edge-tolerant difference, candidates
│   ├── rules.py        # topology rules
│   ├── cnn.py          # patches, network, training
│   ├── pipeline.py     # one board pair in, defects out
│   ├── metrics.py      # matching, F1, AP, bootstrap CIs
│   ├── experiment.py   # tuning, training, test, stress test
│   ├── plots.py        # figures
│   └── __main__.py     # CLI: run | inspect
├── tests/test_pcbdefect.py
├── results/            # metrics, detections, model and figures from the last run
└── requirements.txt
```

## License

Code: MIT, see [LICENSE](LICENSE). DeepPCB belongs to its authors: Tang et al., *On-line PCB Defect Detector On A New PCB Defect Dataset*.
