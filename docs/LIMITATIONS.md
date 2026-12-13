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
- Each problem has only 15 subjects, with 3 held out for testing. The result
  is sensitive to which subjects land in the test split; the subject-level
  bootstrap CI reflects this, but the CI is wide.
- Daily vs Medical caps the daily class at 3000 of 40320 files (sampled across
  subjects) to keep the run tractable on a laptop.
- The graph features are hand-crafted. The choice of statistics and temporal
  windows is a design decision, not a search over all possibilities.
- The raw-coordinate CNN is a small baseline, not a state-of-the-art model.
- The ST-GCN, if included, is a learned model and is not part of the
  "no-training" claim.
- A result on one problem does not imply the same result on another.
