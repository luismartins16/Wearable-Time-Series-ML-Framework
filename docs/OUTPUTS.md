# Reading an experiment

Start with `REPORT.md` and `summary.csv`. Only the validation ranking determines the selected model. A different architecture can score higher on a small holdout. Choosing again from that table would reuse the test data for selection.

## What gets saved

| File or directory | Purpose |
|---|---|
| `recipe.json`, `partition.json`, `environment.json` | Resolved configuration, actual participant assignments, package versions and fingerprint of the ordered input table |
| `search.csv` | Mean and standard deviation of fold macro-F1, candidate parameters and refit length |
| `search/candidate_*/` | Fold summaries, training histories and selected validation checkpoints |
| `selection.json` | Frozen validation choices, full model specifications and sensor groups |
| `models/<name>/checkpoint.pt` | Refit state dictionary, input channels, classes, scaling tensors and hyperparameters |
| `models/<name>/metrics.json` | Overall and per-class scores, normalized and raw confusion matrices, calibration bins and participant summaries |
| `models/<name>/predictions.csv` | Trial and participant keys, start and exclusive stop sample indices, label purity, decisions and class probabilities |
| `models/<name>/errors.csv`, `boundary_errors.csv` | Incorrect windows and error rates for pure versus mixed windows |
| `models/<name>/subjects.csv`, `site_means.csv` | Per-person scores and site-level averages across people |
| `paired_exploratory.csv`, `friedman.json` | Paired comparisons when supported by the number of participants and models |

Pooled macro-F1 gives classes equal weight. The mean participant score first computes macro-F1 separately for each person. All configured classes enter both calculations and an undefined F1 counts as zero. Check class support when interpreting a participant who did not perform every activity. Models with different window lengths may have different evaluation windows.

The percentile interval resamples participant scores with replacement. It estimates uncertainty in the mean participant macro-F1 conditional on these fits. At least two people are required. Few individuals give unstable intervals. Paired model comparisons use signed-rank tests, matched-pairs rank-biserial effects and Holm correction. With three or more models a non-degenerate Friedman comparison includes Kendall's W. Shared training folds, multiple comparisons and reused holdouts constrain inference.

## Additional commands

**EDA** uses development data and the first window specification only. `coverage.csv` counts gaps within retained trial spans. `features.csv` includes time-domain summaries, the strongest non-DC frequency and spectral entropy. `participant_medians.csv` uses one median per participant and class. Pairwise contrasts use only participants with observations in both classes. Benjamini–Hochberg correction covers the exported feature contrasts. Tests remove zero differences and use the exact signed-rank distribution up to 30 nonzero pairs, then a normal approximation.

**Explain** samples windows across reference classes. By default the target is the predicted class logit. Alternatives are the reference logit and the top logit minus the runner-up. The zero baseline is in normalized model units. `attribution.npz` stores signed Integrated Gradients and saliency with window indices and channel names. Networks with a 1D convolution also receive temporal Grad-CAM. `channels.csv` ranks inputs by mean absolute attribution. Inspect `convergence.csv` and `method.json` for integration residuals. A small residual checks numerical completeness. Attribution alone cannot establish causal importance.

**Benchmark** uses synthetic tensors already on the device, with five warm-ups per shape. `latency.csv` reports p50 and p95 batch latency, throughput, parameters, checkpoint size and peak allocated CUDA memory where available. Acquisition, preprocessing, host-to-device input transfer and display latency are outside the measurement.

## Keep experiment data private

Use `runs/` for generated artifacts. Outputs can contain participant IDs, local paths, input-derived features and model weights. Review any exported tables before sharing. Ignore rules are a convenience. Check staged files, notebooks, configuration and plots before publishing. Retain the recipe, coefficients and version metadata with any privately archived model.
