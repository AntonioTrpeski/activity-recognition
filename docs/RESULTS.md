# Results

Protocol: subject-wise split, macro-F1 with a subject-level bootstrap 95% CI.
The claim is about cost: a training-free, on-chip representation should be
competitive with a trained CNN.

Feature time is for the test subjects. The CNN train time is the wall-clock
training time on the training subjects.

## Tennis vs Paper (960 / 960)

| Method | macro-F1 | 95% CI | Accuracy | Feature time (s) | Train time (s) | Inference time (s) |
| --- | --- | --- | --- | --- | --- | --- |
| graph_centroid | 0.881 | 0.833–0.929 | 0.881 | 0.278 | – | 1.635* |
| baseline_centroid | 0.878 | 0.833–0.929 | 0.878 | 0.146 | – | 0.005 |
| graph_logreg | 0.911 | 0.875–0.976 | 0.911 | 0.278 | – | 0.007 |
| baseline_logreg | 0.914 | 0.889–0.976 | 0.914 | 0.146 | – | 0.004 |
| graph_svm | 0.908 | 0.875–0.964 | 0.908 | 0.278 | – | 0.006 |
| baseline_svm | 0.917 | 0.889–0.976 | 0.917 | 0.146 | – | 0.004 |
| graph_rf | 0.896 | 0.866–0.952 | 0.896 | 0.278 | – | 0.076 |
| baseline_rf | 0.892 | 0.866–0.952 | 0.893 | 0.146 | – | 0.063 |
| raw_cnn | 0.887 | 0.883–0.893 | 0.887 | – | 17.810 | 0.084 |

## Ball vs NoBall (1920 / 2880)

| Method | macro-F1 | 95% CI | Accuracy | Feature time (s) | Train time (s) | Inference time (s) |
| --- | --- | --- | --- | --- | --- | --- |
| graph_centroid | 0.678 | 0.660–0.680 | 0.682 | 0.571 | – | 1.560* |
| baseline_centroid | 0.685 | 0.665–0.687 | 0.689 | 0.344 | – | 0.006 |
| graph_logreg | 0.887 | 0.838–0.965 | 0.889 | 0.571 | – | 0.015 |
| baseline_logreg | 0.891 | 0.847–0.965 | 0.893 | 0.344 | – | 0.008 |
| graph_svm | 0.883 | 0.840–0.959 | 0.886 | 0.571 | – | 0.013 |
| baseline_svm | 0.882 | 0.833–0.959 | 0.885 | 0.344 | – | 0.008 |
| graph_rf | 0.903 | 0.888–0.930 | 0.907 | 0.571 | – | 0.075 |
| baseline_rf | 0.910 | 0.895–0.935 | 0.913 | 0.344 | – | 0.087 |
| raw_cnn | 0.905 | 0.875–0.941 | 0.907 | – | 43.573 | 0.238 |

*The centroid inference time includes first-call overhead; the operation is a
distance computation.

## Interpretation

On both problems, the graph features combined with a cheap linear classifier
(logistic regression) are competitive with the trained CNN:

- Tennis vs Paper: graph_logreg 0.911 vs raw_cnn 0.887.
- Ball vs NoBall: graph_logreg 0.887 vs raw_cnn 0.905.

The feature path requires no training for the representation and ~0.01 s for
the classifier; the CNN needs 18–44 s of training.

The truly training-free centroid is competitive on Tennis (0.881 vs 0.887) but
not on Ball vs NoBall (0.678 vs 0.905). The cheap linear classifier is the
reliable choice.

The graph structure itself does not improve accuracy over the non-graph
features. The value is the training-free, on-chip representation, not a
graph-specific accuracy gain.
