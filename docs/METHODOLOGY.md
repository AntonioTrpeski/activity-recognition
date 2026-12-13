# Methodology

## Claim

A hand-crafted graph representation of skeleton data matches a trained
raw-coordinate CNN in cross-subject action recognition, with no training and
on-chip computation.

## Data

NTU-style `.skeleton` files, 25 joints, 3D coordinates. Binary problems:

| Problem | Class 0 | Class 1 |
| --- | --- | --- |
| tennis_paper | TENNIS | PAPER |
| ball_noball | BALL | NOBALL |
| arm_leg | ARM | LEG |
| daily_medical | Daily_Actions | Medical_Conditions |

File names follow `SxxxCxxxPxxxRxxxAxxx.skeleton`; `Sxxx` is the subject used
for the split. When `max_samples_per_class` is set, the cap samples across
subjects so a capped class still spans all subjects.

## Preprocessing

- Select the body with the most joints per frame; pad or truncate to 25 joints.
- Pad or truncate the sequence to a fixed length (last-frame padding).
- Center on joint 0 and scale by the mean joint distance.

## Features

- **Graph:** per-joint position/velocity/acceleration statistics, temporal
  windows, and neighbour aggregation over the NTU bone graph.
- **Baseline:** the same statistics without the graph aggregation. This is the
  control that isolates the contribution of the graph structure.

Both are fixed, analytic computations: no training, hardware-friendly.

## Models

- Graph/baseline features → nearest centroid (training-free), logistic
  regression, linear SVM, or random forest.
- Raw coordinates → a small 2D CNN (PyTorch), trained with early stopping.

## Evaluation

- Subject-wise split; test subjects are disjoint from training and validation.
- Primary metric: macro-F1. Secondary: accuracy, per-class recall.
- 95% CI by bootstrapping over held-out subjects, stratified by class.
- The CNN is trained over `evaluation.cnn_seeds` seeds; the feature
  classifiers are deterministic.
- The split fails if any split ends up single-class.

## Efficiency

The claim is about cost, so the comparison reports feature computation time,
CNN training time, and inference time.
