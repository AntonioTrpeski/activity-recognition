# Skeleton Actions

Cross-subject action recognition on NTU-style `.skeleton` data. The project
compares a **hand-crafted spatio-temporal graph representation** against a
**raw-coordinate CNN** on the same subject-wise splits.

## Claim

A hand-crafted spatio-temporal graph representation of skeleton data is
**competitive** with a trained raw-coordinate CNN in cross-subject action
recognition, while requiring **no training** and being computable **on-chip**.

The graph features are computed analytically: no model training and no learned
inference. The raw-coordinate CNN is a trained baseline. The comparison is
about whether a training-free, on-chip representation can match a learned model
at a fraction of the compute cost.

## Protocol

- **Split by subject**, not by sample. The test subjects are never seen during
  training or model selection.
- **Primary metric:** macro-F1. Secondary: accuracy, per-class recall, confusion
  matrix.
- **95% confidence intervals** by bootstrapping over held-out subjects.
- **No test-as-validation.** Early stopping uses a separate validation split.
- **Multiple seeds** for the CNN; the graph classifier is deterministic.
- **Report feature computation time and inference time**, because the on-chip
  motivation is part of the claim.

## Repository layout

```
skeleton-actions/
├── configs/                  # one YAML per binary problem
├── docs/                     # methodology, results, limitations
├── src/skeleton_actions/
│   ├── data/                 # parsing, manifest, preprocessing, cache
│   ├── splits/               # subject-wise splits
│   ├── features/             # graph construction, graph features, baseline features
│   ├── models/               # classical classifiers, raw CNN, ST-GCN
│   ├── evaluation/           # metrics, cross-validation, plots
│   ├── config.py             # typed YAML config
│   ├── logging_utils.py
│   └── cli.py                # manifest, features, train, evaluate, compare
├── tests/
├── pyproject.toml
├── LICENSE
└── README.md
```

## Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

The raw CNN and ST-GCN use PyTorch. The graph features use NumPy/SciPy and a
scikit-learn classifier.

## Quickstart

```bash
# Build the data manifest for a problem
skeleton-actions manifest --config configs/tennis_paper.yaml

# Compute graph and baseline features
skeleton-actions features --config configs/tennis_paper.yaml

# Train and evaluate the graph-feature classifier
skeleton-actions train --config configs/tennis_paper.yaml --model logreg

# Train and evaluate the raw-coordinate CNN
skeleton-actions train --config configs/tennis_paper.yaml --model raw_cnn

# Run the full comparison
skeleton-actions compare --config configs/tennis_paper.yaml
```

## Data layout

The configs point at the existing class directories:

```
CV Proj/
├── ARM/  LEG/
├── TENNIS/  PAPER/
├── Medium_Problem/BALL/  Medium_Problem/NOBALL/
├── Daily_Actions/  Medical_Conditions/
```

File names follow the NTU pattern `SxxxCxxxPxxxRxxxAxxx.skeleton`, where `Sxxx`
is the subject. The subject ID is used for the cross-subject split.

## Status

The pipeline is implemented and runs end-to-end. Results for four binary
problems are in [`docs/RESULTS.md`](docs/RESULTS.md). On every problem the
hand-crafted features with a cheap linear classifier match or beat the trained
raw-coordinate CNN (e.g. Arm vs Leg: graph 0.939 vs CNN 0.886) while requiring
no training, and the CNN needs 14–100 s of training per problem. The graph
aggregation itself does not improve accuracy over the non-graph features; the
value is the training-free, on-chip representation, not a graph-specific
accuracy gain.

## Citation

```bibtex
@software{trpeski_skeleton_actions_2025,
  author  = {Trpeski, Antonio},
  title   = {Skeleton Actions: Cross-Subject Skeleton Action Recognition},
  year    = {2025},
  url     = {https://github.com/AntonioTrpeski/skeleton-actions},
  version = {0.1.0}
}
```

## License

MIT. See [LICENSE](LICENSE).
