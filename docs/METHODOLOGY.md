# Methodology

## Claim

A hand-crafted spatio-temporal graph representation of skeleton data is
competitive with a trained raw-coordinate CNN in cross-subject action
recognition, while requiring no training and being computable on-chip.

The graph features are computed analytically. The raw-coordinate CNN is a
trained baseline. The comparison is about whether a training-free, on-chip
representation can match a learned model at a fraction of the compute cost.

## Data

NTU-style `.skeleton` files with 25 joints and 3D coordinates. The binary
problems are:

| Problem | Class 0 | Class 1 |
| --- | --- | --- |
| tennis_paper | TENNIS (A065) | PAPER (A076) |
| ball_noball | BALL (A064, A065, A066) | NOBALL (A077, A093, A097) |
| arm_leg | ARM (grouped codes) | LEG (grouped codes) |
| daily_medical | Daily_Actions | Medical_Conditions |

File names follow the NTU pattern `SxxxCxxxPxxxRxxxAxxx.skeleton`, where `Sxxx`
is the subject id used for the cross-subject split.

When `max_samples_per_class` is set (Daily vs Medical), the cap samples across
subjects proportionally instead of taking the first files alphabetically, so a
capped class still spans all subjects.

## Preprocessing

- Parse each `.skeleton` file and select the body with the most joints in each
  frame; pad or truncate to 25 joints.
- Pad or truncate the sequence to a fixed length using last-frame padding.
- Normalize by centering on joint 0 and scaling by the mean joint distance.

## Graph representation

- **Nodes:** the 25 joints.
- **Edges:** the NTU kinematic tree (bone connectivity).
- **Node features:** position, velocity, and acceleration statistics; optional
  Morlet wavelet power per joint.
- **Temporal aggregation:** mean, standard deviation, min, max, and windowed
  statistics over 5- and 10-frame windows.
- **Graph aggregation:** the mean of each per-joint feature over the graph
  neighbours.
- **Graph-level descriptors:** mean/std of the correlation adjacency and the
  mean degree.

All of these are fixed, analytic computations. No training is needed to produce
them, and they can be implemented in hardware.

## Features

- **Graph features:** the per-joint statistics plus the neighbour aggregation
  and graph-level descriptors.
- **Baseline features:** the same statistics without the graph aggregation.
  This is the control that isolates the contribution of the graph structure.

## Models

- Graph features → nearest centroid (training-free), logistic regression,
  linear SVM, or random forest.
- Raw coordinates → a small 2D CNN (PyTorch), trained with early stopping.
- Optional: ST-GCN on the bone graph as a learned graph baseline.

## Splits

- **Subject-wise split.** Test subjects are disjoint from training and
  validation subjects. No sample-level leakage.

## Evaluation

- Primary metric: **macro-F1**.
- Secondary: accuracy, per-class recall.
- 95% confidence intervals by bootstrapping over held-out subjects, stratified
  by class so the CI is defined even when one class has few test subjects.
- No test-as-validation: early stopping uses a separate validation split.
- The CNN is trained over `evaluation.cnn_seeds` seeds and reported as the mean
  with the seed spread; the feature classifiers are deterministic.
- The split fails loudly if any split ends up with a single class, because a
  single-class test set would make a binary evaluation meaningless.

## Efficiency

The claim is about cost, so the comparison reports:

- **Feature computation time** for the graph and baseline representations.
- **Training time** for the CNN (the feature path has none).
- **Inference time** for each classifier and the CNN.

The graph features are a fixed computation: no training, no learned weights,
and a small, hardware-friendly operation count.
