# Limitations

- The claim is about cost, not accuracy. The graph features are competitive
  with the CNN, not better, and the graph structure adds no accuracy over the
  non-graph features.
- The class groupings are shorthand (e.g. "NoBall" is unrelated arm actions).
  The claim is about the representation, not the semantic labels.
- The data is a subset of NTU-style recordings; subject count and class
  balance vary by problem.
- Each problem has 15 subjects, 3 held out for testing. The subject bootstrap
  CI reflects this, but the CI is wide.
- Daily vs Medical caps the daily class at 3000 of 40320 files to stay
  tractable on a laptop.
- The features are hand-crafted; the statistics and temporal windows are a
  design decision, not a search.
- The raw-coordinate CNN is a small baseline, not a state-of-the-art model.