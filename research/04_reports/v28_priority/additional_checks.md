# Exploratory checks added while fitting the DenseNet models

The primary contrast and protocol are unchanged. Before evaluating the new checkpoints on the held-out cohorts, we added descriptive checks.

- Compare 224 top-quarter selections between training seeds at fixed architecture and arm to contextualize changes within a model.
- Remove all 18 inferred internal test groups containing a member of the 40 cross-partition near-duplicate candidates. Recompute k and rankings on the other 793 images.
- Simulate batches of 100 images drawn without replacement within batch in BDCXR, 25 slots. Use 20, 50 or 80 positive labels per batch to isolate the effect of the class mix. This exercise uses labels only to define scenarios.
- In BDCXR, test a duplicate evaluation of the original 224 pixels, a 160-pixel intermediate bilinear resize, direct Lanczos to 224, and an additional grayscale JPEG quality-75 encode/decode after the standard resize. No training on those alternative pipelines. These scenarios do not estimate the frequency of processing changes in practice.
- These checks and the historical six-resolution sweep are exploratory. They have no role in model selection.
