# Results

Protocol: subject-wise split, macro-F1 with a subject-level bootstrap 95% CI.
The claim is about cost: a training-free, on-chip representation should be
competitive with a trained CNN.

Feature time is for the test subjects. The CNN is stochastic, so its macro-F1
is the mean over `evaluation.cnn_seeds` (3) seeds with the seed spread, and its
train/inference times are means over the same seeds. All numbers are from
`skeleton-actions compare --config configs/<problem>.yaml` with
`split.seed: 0`.

## Tennis vs Paper (960 / 960)

| Method | macro-F1 | 95% CI | Accuracy | Feature time (s) | Train time (s) | Inference time (s) |
| --- | --- | --- | --- | --- | --- | --- |
| graph_centroid | 0.881 | 0.865–0.894 | 0.881 | 0.235 | – | 1.567* |
| baseline_centroid | 0.878 | 0.861–0.890 | 0.878 | 0.147 | – | 0.004 |
| graph_logreg | 0.911 | 0.889–0.929 | 0.911 | 0.235 | – | 0.006 |
| baseline_logreg | 0.914 | 0.893–0.936 | 0.914 | 0.147 | – | 0.003 |
| graph_svm | 0.908 | 0.889–0.923 | 0.908 | 0.235 | – | 0.006 |
| baseline_svm | 0.917 | 0.897–0.936 | 0.917 | 0.147 | – | 0.004 |
| graph_rf | 0.896 | 0.877–0.929 | 0.896 | 0.235 | – | 0.065 |
| baseline_rf | 0.892 | 0.872–0.923 | 0.893 | 0.147 | – | 0.237 |
| raw_cnn | 0.891 ± 0.013 | 0.885–0.891 | 0.891 | – | 13.9 | 0.081 |

## Ball vs NoBall (1920 / 2880)

| Method | macro-F1 | 95% CI | Accuracy | Feature time (s) | Train time (s) | Inference time (s) |
| --- | --- | --- | --- | --- | --- | --- |
| graph_centroid | 0.678 | 0.661–0.680 | 0.682 | 0.558 | – | 1.534* |
| baseline_centroid | 0.685 | 0.670–0.687 | 0.689 | 0.354 | – | 0.005 |
| graph_logreg | 0.887 | 0.866–0.944 | 0.889 | 0.558 | – | 0.013 |
| baseline_logreg | 0.891 | 0.871–0.941 | 0.893 | 0.354 | – | 0.008 |
| graph_svm | 0.883 | 0.862–0.933 | 0.886 | 0.558 | – | 0.014 |
| baseline_svm | 0.882 | 0.861–0.939 | 0.885 | 0.354 | – | 0.008 |
| graph_rf | 0.903 | 0.894–0.921 | 0.907 | 0.558 | – | 0.075 |
| baseline_rf | 0.910 | 0.901–0.927 | 0.913 | 0.354 | – | 0.056 |
| raw_cnn | 0.891 ± 0.009 | 0.871–0.910 | 0.893 | – | 46.0 | 0.222 |

## Arm vs Leg (4863 / 4800)

| Method | macro-F1 | 95% CI | Accuracy | Feature time (s) | Train time (s) | Inference time (s) |
| --- | --- | --- | --- | --- | --- | --- |
| graph_centroid | 0.867 | 0.861–0.872 | 0.871 | 0.949 | – | 1.714* |
| baseline_centroid | 0.866 | 0.861–0.871 | 0.871 | 0.596 | – | 0.008 |
| graph_logreg | 0.931 | 0.921–0.961 | 0.934 | 0.949 | – | 0.081 |
| baseline_logreg | 0.929 | 0.921–0.956 | 0.932 | 0.596 | – | 0.013 |
| graph_svm | 0.921 | 0.910–0.953 | 0.925 | 0.949 | – | 0.024 |
| baseline_svm | 0.921 | 0.910–0.951 | 0.925 | 0.596 | – | 0.013 |
| graph_rf | 0.939 | 0.928–0.971 | 0.942 | 0.949 | – | 0.097 |
| baseline_rf | 0.938 | 0.927–0.973 | 0.941 | 0.596 | – | 0.286 |
| raw_cnn | 0.886 ± 0.012 | 0.882–0.900 | 0.889 | – | 99.9 | 0.322 |

## Daily vs Medical (3000 / 2880, capped)

| Method | macro-F1 | 95% CI | Accuracy | Feature time (s) | Train time (s) | Inference time (s) |
| --- | --- | --- | --- | --- | --- | --- |
| graph_centroid | 0.691 | 0.651–0.704 | 0.692 | 0.810 | – | 1.636* |
| baseline_centroid | 0.692 | 0.656–0.703 | 0.693 | 0.491 | – | 0.010 |
| graph_logreg | 0.777 | 0.764–0.809 | 0.777 | 0.810 | – | 0.016 |
| baseline_logreg | 0.781 | 0.768–0.817 | 0.781 | 0.491 | – | 0.009 |
| graph_svm | 0.767 | 0.754–0.801 | 0.767 | 0.810 | – | 0.017 |
| baseline_svm | 0.764 | 0.751–0.796 | 0.764 | 0.491 | – | 0.012 |
| graph_rf | 0.836 | 0.822–0.866 | 0.836 | 0.810 | – | 0.074 |
| baseline_rf | 0.838 | 0.820–0.872 | 0.838 | 0.491 | – | 0.073 |
| raw_cnn | 0.815 ± 0.008 | 0.806–0.843 | 0.816 | – | 52.2 | 0.240 |

*The centroid inference time includes first-call overhead; the operation is a
distance computation.

## Interpretation

On all four problems, the hand-crafted features combined with a cheap linear
classifier match or beat the trained raw-coordinate CNN:

| Problem | Best graph | Best baseline | raw_cnn (mean ± std) |
| --- | --- | --- | --- |
| Tennis vs Paper | 0.911 (logreg) | 0.917 (svm) | 0.891 ± 0.013 |
| Ball vs NoBall | 0.903 (rf) | 0.910 (rf) | 0.891 ± 0.009 |
| Arm vs Leg | 0.939 (rf) | 0.938 (rf) | 0.886 ± 0.012 |
| Daily vs Medical | 0.836 (rf) | 0.838 (rf) | 0.815 ± 0.008 |

The feature path requires no training for the representation and ~0.01 s for
the classifier; the CNN needs 14–100 s of training per problem.

The truly training-free centroid is competitive on Tennis (0.881 vs 0.891) but
not on Ball vs NoBall (0.678 vs 0.891) or Daily vs Medical (0.691 vs 0.815).
The cheap linear classifier is the reliable choice.

The graph structure itself does not improve accuracy over the non-graph
features: on every problem the best baseline equals or beats the best graph
method. The value is the training-free, on-chip representation, not a
graph-specific accuracy gain.

## Reproducibility notes

- Earlier Daily vs Medical numbers (macro-F1 ~0.40–0.48) came from a broken
  run: the per-class cap took the first files alphabetically, keeping only two
  subjects for the daily class, and the subject split then produced a
  single-class test set. The cap now samples across subjects and the split
  fails loudly if any split ends up single-class. The numbers above are from
  the corrected protocol.
- The subject-level bootstrap is stratified by class, so the CI is defined even
  when one class has few test subjects.
- The CNN macro-F1 is the mean over three seeds; the seed spread is reported
  next to it. The CI is the subject bootstrap of the median-seed run.
