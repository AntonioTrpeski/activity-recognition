# Results

Protocol: subject-wise split, macro-F1 with a subject-level bootstrap 95% CI.
The graph features are the baseline features plus neighbour aggregation over the
bone adjacency and three graph-level descriptors. The comparison isolates the
contribution of the graph structure.

## Tennis vs Paper (960 / 960)

| Method | macro-F1 | 95% CI | Accuracy |
| --- | --- | --- | --- |
| graph_logreg | 0.914 | 0.875–0.976 | 0.914 |
| baseline_logreg | 0.914 | 0.889–0.976 | 0.914 |
| graph_svm | 0.914 | 0.875–0.976 | 0.914 |
| baseline_svm | 0.914 | 0.889–0.964 | 0.914 |
| graph_rf | 0.890 | 0.855–0.952 | 0.890 |
| baseline_rf | 0.892 | 0.866–0.952 | 0.893 |
| raw_cnn | 0.887 | 0.883–0.893 | 0.887 |

## Ball vs NoBall (1920 / 2880)

| Method | macro-F1 | 95% CI | Accuracy |
| --- | --- | --- | --- |
| graph_logreg | 0.886 | 0.838–0.965 | 0.888 |
| baseline_logreg | 0.891 | 0.847–0.965 | 0.893 |
| graph_svm | 0.887 | 0.840–0.959 | 0.889 |
| baseline_svm | 0.887 | 0.840–0.959 | 0.889 |
| graph_rf | 0.908 | 0.893–0.940 | 0.912 |
| baseline_rf | 0.910 | 0.895–0.935 | 0.913 |
| raw_cnn | 0.905 | 0.875–0.941 | 0.907 |

## Interpretation

On both problems, the graph features do not improve over the non-graph
features. The graph aggregation adds nothing; the hand-crafted kinematic
statistics are the driver. The raw-coordinate CNN is competitive but slightly
worse than the best feature-based classifier.

The claim that a graph representation improves cross-subject recognition is
not supported by these two problems. The improvement over the raw CNN comes
from the hand-crafted statistics, not from the graph structure.
