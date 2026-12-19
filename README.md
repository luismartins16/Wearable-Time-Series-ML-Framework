# Wearable Time Series ML Framework

**How well does a wearable classifier work on people it has never seen?** This Python framework turns labelled multichannel signals into participant-independent experiments. It compares five PyTorch architectures, keeps model selection separate from final evaluation and traces individual predictions back to the input channels.

[Try the notebook](notebooks/01_participant_validation.ipynb) · [Bring your own data](docs/DATA.md) · [Run experiments](docs/EXPERIMENTS.md) · [Interpret outputs](docs/OUTPUTS.md) · [Source and rights](NOTICE.md)

![Generated acceleration and rotation signals with the distribution of development windows](docs/assets/synthetic-signals.png)

*Generated example only. Eight artificial participants, four sites, two trials each. No participant recordings, study results or pretrained weights are included.*

## Run a first experiment

Use **64-bit Python 3.12** or 3.11. Start in the repository root. The CPU demo needs no downloads beyond Python dependencies. Use a fresh output directory for each run.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c requirements/validated-cpu.txt ".[test]"
.\.venv\Scripts\wearable-ml.exe demo --out runs/demo
.\.venv\Scripts\python.exe -m pytest -q
```

**Linux or macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ".[test]"
wearable-ml demo --out runs/demo
python -m pytest -q
```

Open `runs/demo/experiment/REPORT.md`. The demo generates signals, profiles the development cohort, fits CNN and CNN-BiLSTM candidates, refits both, evaluates an unseen site and explains three predictions from the validation winner. Explore `runs/demo/eda/signals.png` and `runs/demo/explanations/importance.png` alongside the report.

For the other commands, activate the environment or replace `wearable-ml` with `.\.venv\Scripts\wearable-ml.exe` on Windows. The module entry point is `python -m wearable_ml`. Install `".[test,notebook]"` for the notebook and select this environment as its kernel in your editor.

## Where to look

| Engineering question | Implementation |
|---|---|
| Can different exports share one input contract? | [CSV, NPZ and UCI HAR adapters](src/wearable_ml/data.py) validate channel order, labels, chronology and grouping. |
| How are data gaps and transitions handled? | [Window generation](src/wearable_ml/data.py) splits discontinuities before filtering. Three labelling policies expose the effect of mixed windows. |
| What patterns distinguish classes? | [Development analysis](src/wearable_ml/analysis.py) extracts temporal and spectral features and compares paired participant summaries. |
| How is leakage controlled? | [Group partitions](src/wearable_ml/splits.py) precede windowing. [Training](src/wearable_ml/training.py) learns scaling and class weights within each training fold. |
| Which model transfers best? | [Search and refit](src/wearable_ml/pipeline.py) rank CNN, BiLSTM, BiGRU, CNN-BiLSTM and Transformer Encoder configurations by mean validation macro-F1. |
| Where does the model fail? | [Reports](src/wearable_ml/reports.py) include calibration, confusion matrices, boundary errors, participant bootstrap intervals and paired comparisons. |
| Which sensors matter? | [Attribution](src/wearable_ml/explain.py) checks checkpoint predictions before explaining them. Retrained sensor subsets answer a separate question about removing inputs. |
| What is the runtime cost? | [Benchmark](src/wearable_ml/benchmark.py) measures parameter count, throughput and forward-pass latency at two batch sizes. |

## Choose a recipe

| Recipe | Purpose |
|---|---|
| [Demo](configs/demo.yaml) | Short two-model experiment with a reserved site |
| [Binary LOSO](configs/loso.yaml) | Same CSV, one sensor, two categories and leave-one-subject-out selection |
| [Architecture search](configs/search.yaml) | Five architectures and leave-one-site-out validation within development, plus an external site |
| [NPZ](configs/demo_npz.yaml) | Reuse the canonical sample archive |
| [UCI HAR](configs/uci_har.yaml) | Optional local benchmark with the original train/test separation |

The synthetic tasks check software behaviour. Real applications require consistent units, sensor alignment, sampling rates and reliable annotations. The pipeline is designed for offline classification. Read the [validation assumptions](docs/EXPERIMENTS.md) before interpreting scores. See [provenance](NOTICE.md) for the distinction between adapted research components and this framework.
