# Limitations

- The claim is about **cost**, not accuracy. The graph features are competitive
  with the trained CNN, not better. The graph structure itself does not improve
  accuracy over the non-graph features; the hand-crafted statistics are the
  driver.
- The class groupings are shorthand. For example, "NoBall" is a set of
  unrelated arm actions, and "Arm" includes many non-arm actions. The claim is
  about the representation, not the semantic labels.
- The data is a subset of NTU-style recordings. The subject count and class
  balance vary by problem.
- The graph features are hand-crafted. The choice of statistics and temporal
  windows is a design decision, not a search over all possibilities.
- The raw-coordinate CNN is a small baseline, not a state-of-the-art model.
- The ST-GCN, if included, is a learned model and is not part of the
  "no-training" claim.
- A result on one problem does not imply the same result on another.
