# Methodology

## Claim

A hand-crafted spatio-temporal graph representation of skeleton data improves
cross-subject action recognition over a raw-coordinate CNN on NTU-style data.

The graph features are computed analytically, so they require no model training
and are cheap at inference. The raw-coordinate CNN is a learned baseline.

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

## Preprocessing

- Parse each `.skeleton` file and select the body with the most joints in each
  frame; pad or truncate to 25 joints.
- Pad or truncate the sequence to a fixed length using last-frame padding.
- Normalize by centering on joint 0 and scaling by the mean joint distance.

## Graph representation

- **Nodes:** the 25 joints.
- **Edges:** the NTU kinematic tree (bone connectivity).
- **Node features:** position, velocity, and acceleration statistics.
- **Edge features:** bone vectors and relative velocities.
- **Temporal aggregation:** mean, standard deviation, min, max, and windowed
  statistics over 5- and 10-frame windows.

## Features

- **Graph features:** per-joint kinematic statistics aggregated over the graph
  adjacency.
- **Baseline features:** the same statistics without graph aggregation. This is
  the control that isolates the contribution of the graph structure.

## Models

- Graph features → logistic regression, linear SVM, or random forest.
- Raw coordinates → a small 2D CNN (PyTorch).
- Optional: ST-GCN on the bone graph as a learned graph baseline.

## Splits

- **Subject-wise split.** Test subjects are disjoint from training and
  validation subjects. No sample-level leakage.
- The split is stratified by class where possible.

## Evaluation

- Primary metric: **macro-F1**.
- Secondary: accuracy, per-class recall, confusion matrix.
- 95% confidence intervals by bootstrapping over held-out subjects.
- No test-as-validation: early stopping uses a separate validation split.
- Multiple seeds for the CNN; the graph classifier is deterministic.
- Report feature computation time and inference time, because the on-chip
  motivation is part of the claim.
