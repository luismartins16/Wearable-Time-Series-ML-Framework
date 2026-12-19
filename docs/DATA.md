# Input contract

Prepare uniformly sampled, labelled numeric channels for each trial. Keep data local under `data/` and private recipes in `configs/*.local.yaml`. All data and model-variant paths resolve relative to the YAML file. Command outputs resolve relative to the terminal working directory.

## CSV

Use a file or a directory of CSV files with headers. Directory input recursively reads every `*.csv` in sorted path order. Keep generated outputs elsewhere. For each participant and trial, samples must already be in acquisition order across files.

```csv
subject,site,trial,sample,label,ax,ay,az,gx,gy,gz
s01,lab_a,t1,0,rest,0.01,0.02,1.00,0.01,0.03,0.04
s01,lab_a,t1,1,rest,0.02,0.01,0.98,0.01,0.02,0.03
```

These two illustrative rows show the schema. Each continuous segment must cover a full window to contribute examples.

- `subject` must identify the same person globally. A participant cannot occur in several sites or partitions. `trial` identifies one recording within that participant.
- `sample` is an integer index. Missing indices break a segment. Preserve gaps when excluding invalid samples. Duplicate and decreasing indices raise errors.
- `label` is required for every retained row, even with `predict`. Labels are read as strings. Quote numeric codes in YAML. Class order defines the output indices and resolves majority ties.
- `site` is optional except for site-based evaluation. Optional `split` must contain both `train` and `test`. This fixes the holdout and cannot be combined with a YAML holdout policy.
- Each sensor group lists distinct numeric channels in model order. The framework assumes aligned axes and units across files. It does not resample or infer orientation. Retained values must be finite.
- Mark unusable rows with `excluded_labels` before mapping. If exclusion removes a whole participant the adapter stops for cohort review. Unexpected labels also stop the run.

For a new device, copy a recipe and replace its data block. For example, the following configuration maps custom headers and merges two movement codes. Update any ablations to match the new sensor names.

```yaml
data:
  format: csv
  path: ../data/recordings
  hz: 100
  columns: {subject: person_id, trial: session_id, sample: frame, label: code}
  sensors:
    wrist: [acc_x, acc_y, acc_z]
    ankle: [rot_x, rot_y, rot_z]
  magnitudes: [wrist]
  classes: [rest, movement]
  label_map: {'0': rest, '1': movement, '2': movement}
  excluded_labels: ['-1']
  lowpass_hz: 20
  filter_order: 4
```

## NPZ conversion

```bash
wearable-ml generate --out data/synthetic.csv
wearable-ml convert configs/demo.yaml --out data/synthetic.npz
wearable-ml plan configs/demo_npz.yaml
```

The archive holds a numeric `X[samples, channels]`, ordered `channels`, scalar `hz` and parallel `subject`, `trial`, `sample`, `site`, `split` and `label` arrays. Loading uses `allow_pickle=False`. Conversion preserves gaps and trial identifiers. It applies label mapping and exclusions once, before filtering, derived magnitudes, scaling or windowing. Regenerate the archive if those mappings or exclusions change. Channel order and frequency must match the recipe. Arbitrary legacy NPZ layouts require an adapter.

## Optional UCI HAR benchmark

Obtain the [Human Activity Recognition Using Smartphones dataset from UCI](https://archive.ics.uci.edu/dataset/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones) separately. Follow the source's terms and citation guidance. Place the extracted `train/` and `test/` trees directly inside `data/UCI HAR Dataset/`. Each partition must include its subject vector, label vector and `Inertial Signals/` matrices. The [recipe](../configs/uci_har.yaml) selects body acceleration and gyroscope channels.

```bash
wearable-ml plan configs/uci_har.yaml
wearable-ml run configs/uci_har.yaml --out runs/uci
```

Each official 128-sample row is one trial. Window and stride are both 128 to emit one example per row and preserve the original overlap between rows. Do not concatenate the overlapping windows. The official training subjects form the development set. The test subjects remain reserved. Synthetic tests exercise the layout and split logic without redistributing the recordings.
