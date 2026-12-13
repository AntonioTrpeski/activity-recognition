# Activity Recognition

Cross-subject skeleton action recognition on NTU-style `.skeleton` data.
Hand-crafted spatio-temporal graph features vs a trained raw-coordinate CNN.

## Claim

A hand-crafted graph representation of skeleton data matches a trained
raw-coordinate CNN in cross-subject action recognition, with no training and
on-chip computation.

## Results

Subject-wise splits, macro-F1. Full tables in [docs/RESULTS.md](docs/RESULTS.md).

| Problem | Best graph | Best baseline | raw_cnn |
| --- | --- | --- | --- |
| Tennis vs Paper | 0.911 | 0.917 | 0.891 |
| Ball vs NoBall | 0.903 | 0.910 | 0.891 |
| Arm vs Leg | 0.939 | 0.938 | 0.886 |
| Daily vs Medical | 0.836 | 0.838 | 0.815 |

The graph structure adds no accuracy over the non-graph features. The value is
a training-free, on-chip representation.

## Install

```bash
pip install -e ".[dev]"
```

## Usage

```bash
skeleton-actions manifest --config configs/tennis_paper.yaml
skeleton-actions compare --config configs/tennis_paper.yaml
```

Commands: `manifest`, `features`, `train`, `evaluate`, `compare`.

## Layout

```
configs/    one YAML per problem
docs/       methodology, results, limitations
src/        package
tests/
```

## License

MIT. See [LICENSE](LICENSE).
