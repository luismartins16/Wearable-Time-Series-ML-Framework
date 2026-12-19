# Experiment guide

Run these commands from the repository root with the installed environment active. Start with the short experiment. The larger search retains every fold checkpoint and can consume several gigabytes.

```bash
wearable-ml generate --out data/synthetic.csv
wearable-ml plan configs/demo.yaml
wearable-ml eda configs/demo.yaml --out runs/eda
wearable-ml run configs/demo.yaml --out runs/base
wearable-ml benchmark runs/base --out runs/cost
wearable-ml explain runs/base --steps 128 --out runs/explanations
wearable-ml ablate runs/base --out runs/sensors
```

Skip `generate` if the file already exists. The single-command `demo` creates its CSV under its own output directory instead. Use `runs/demo/experiment` as the input run to analyze that demo. Never put outputs in the source CSV directory.

## Data preparation and splits

The [configuration schema](../src/wearable_ml/config.py) rejects unknown keys. Use fixed subject or site lists for a predefined test set, or `holdout_fraction` for seeded selection. Use string identifiers, including quotes around numeric IDs. An official split takes precedence and conflicts raise an error.

| Validation method | Development split | Holdout by fraction |
|---|---|---|
| `grouped` | Shuffle unique subject IDs with the seed and divide evenly among `folds` | Subject |
| `loso` | Leave each participant out once | Subject |
| `loio` | Leave each institution or site out once | Site |

Each subject belongs to exactly one site. Grouped folds balance subject count. They do not stratify labels. Ensure that each training fold contains every class. A participant with no eligible window stops training. An explicit site holdout is useful even for grouped CV. With LOIO the holdout must be site-disjoint.

- Signals are processed within continuous trial segments. Optional zero-phase Butterworth low-pass filtering uses future samples inside a segment. This suits offline analysis. A streaming deployment needs a separate causal design and validation.
- Derived vector magnitudes follow filtering. The model input shape is **windows × time × channels**. Set `window` and `stride` in samples or give a fractional `overlap` instead of stride. A missing overlap defaults to 0.5. Stride is rounded to the closest integer with a minimum of one.
- `majority` resolves ties by class order. `center` uses the sample at index `window // 2`. `min_purity` applies to the assigned class. `strict_pure` discards windows crossing class boundaries.
- Fit standardization, min–max scaling or identity per channel using only training windows. Overlap gives repeated samples additional weight. Training can use inverse class frequency weights computed from that fold. Neither labels nor statistics from test participants enter selection.

## Selection and refit

```bash
wearable-ml run configs/loso.yaml --out runs/binary
wearable-ml plan configs/search.yaml
wearable-ml run configs/search.yaml --out runs/search
```

The LOSO recipe intentionally has no holdout. Its scores describe **model selection**. The wider search on the synthetic CSV creates 80 candidates, three development folds and five final refits. Planning reads the input schema, enumerates fits and checks the partition. It does not evaluate model feasibility or window coverage.

1. Enumerate the Cartesian grid over architecture, window, stride or overlap, batch, learning rate, dropout, weight decay, normalization and class weighting. Each entry is a YAML list. Optional `variants` map architectures to [variant definitions](../configs/models/variants). Use separate runs for changes to network structure.
2. Fit with AdamW and cross-entropy, optional StepLR and early stopping. Each fold retains the earliest epoch reaching its maximum validation macro-F1. The highest unweighted mean across folds wins within each architecture. Exact ties favour the first candidate in recipe order.
3. Freeze the overall validation winner and each architecture's winning configuration before accessing test scores. Refit from scratch on development participants using the median selected epoch count rounded half up.
4. Evaluate reserved participants with the refit. Without a holdout, predictions come from the selected out-of-fold checkpoints. Choosing the epoch and candidate on those folds introduces optimism. Use a reserved cohort for an independent estimate.

Set `device` to `cpu`, `cuda` or `auto` and `threads` to the desired CPU thread count. Final scoring uses CPU checkpoints. Seeds are recorded. Numerical differences across devices and library versions remain possible. The [reference constraints](../requirements/validated-cpu.txt) cover direct dependencies only.

The historical Transformer uses time pooling without explicit positional encoding. It is an order-insensitive baseline in evaluation mode. The BiGRU flattens temporal features, so wider windows increase its classifier size. The CNN-BiLSTM and BiGRU can have additional fixed output dropout in the architecture definition.

## Post-hoc analysis

```bash
wearable-ml explain runs/base --model custom_cnn --target reference --limit 8 --steps 128 --out runs/reference
wearable-ml explain runs/base --model custom_cnn --target contrast --limit 8 --steps 128 --out runs/contrast
wearable-ml ablate runs/base --model custom_cnn --out runs/cnn-subsets
wearable-ml benchmark runs/base --repeats 100 --threads 1 --out runs/timing
wearable-ml predict runs/base data/new_labelled.csv --out runs/external
```

The last command requires a separate labelled source using the training schema and previously unseen subject IDs. It reuses the saved model and scaling. Keep the recipe and checkpoints together. Only open trusted run folders.

Explanations and ablations reread the original inputs and verify a digest of the canonical table. Keep that data at its recorded location. Interpretability uses frozen models. Compare identical targets and sample indices at different integration step counts to check numerical convergence. For sensor ablations, configure the retained groups before training. Each subset and an all-sensors reference are trained again with frozen hyperparameters and refit epoch count. With no holdout they also receive fresh fold fits. Treat repeated evaluation of the same cohort as exploratory.
