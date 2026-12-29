# Output Structure

Every pipeline run writes under a single station directory:

```
{output_dir}/{network}.{station}.{location}.{channel}/      ← station_dir
            └─ "VG.OJN.00.EHZ"                              ← nslc
```

`output_dir` defaults to `os.getcwd()` when not provided; pass `root_dir=...` to anchor relative paths under a chosen project root.

---

## Full Directory Tree

```
{station_dir}/
│
├── tremor/                                                   # CalculateTremor
│   ├── daily/                                                # Per-day CSVs (removed when cleanup_daily_dir=True)
│   ├── figures/{YYYY-MM-DD}.png                              # Per-day band plots (plot_daily=True)
│   ├── tremor-interpolated_{nslc}_{start}-{end}.csv          # Merged tremor CSV (DateTime index); reused by run() unless overwrite=True
│   ├── tremor-non-interpolated_{nslc}_{start}-{end}.csv      # Same, before gap interpolation
│   └── tremor-interpolated_{nslc}_{start}-{end}.{png,pdf}    # Merged summary plot (save_plot=True)
│
├── training/                                                 # TrainingModel
│   ├── training.config.yaml                                  # tm.save_config() — auto-written at end of fit()
│   ├── labels/                                               # LabelBuilder (via tm.build_label())
│   │   ├── label_{start}_{end}_step-{N}-{unit}_dtf-{D}_ie-{0|1}.csv   # Window labels (id, is_erupted)
│   │   ├── label_…_distribution.png                          # Class-balance plot
│   │   ├── eruption_dates_{volcano_id}.csv                   # Eruption dates used for labelling
│   │   └── label.config.yaml                                 # LabelConfig — auto-written by LabelBuilder.build()
│   ├── tremor/
│   │   ├── tremor-matrix_{start}_{end}_ws-{W}.csv            # TremorMatrixBuilder windowed matrix
│   │   └── per_method/                                       # Per-column matrices (save_tremor_matrix_per_method=True)
│   ├── features/{cv-slug}/
│   │   ├── extracted/features-matrix_{basename}_{column}.parquet  # Per-tremor-column tsfresh output
│   │   ├── features-matrix_{basename}.parquet                # Full tsfresh feature matrix (Snappy Parquet)
│   │   ├── features-label_{basename}.csv                     # Aligned binary labels
│   │   ├── seed/{seed:05d}.csv                               # Top-N features per seed
│   │   ├── seed/figures/{seed:05d}.png                       # Per-seed importance plots (plot_features=True)
│   │   ├── resampled/{seed:05d}.csv                          # Per-seed (id + is_erupted) — features recovered via features_df.loc[ids]
│   │   ├── significant_features.csv                          # Raw per-seed rows concatenated (features + score = p-value / importance)
│   │   ├── top_features.csv                                  # Full ranked list (features, frequency, score_mean, score_std, alias=ft_N, description)
│   │   ├── top_{N}_features.csv                              # Top-N subset of top_features.csv (same columns)
│   │   ├── top_{N}_features.png                              # Aggregated importance plot
│   │   └── sweep/{mode}/{classifier-name}/                   # ⚠ Experimental — FeatureCountSweep outputs (sweep_feature_count)
│   │       ├── cv_scores.csv                                 # Aggregated summary (N, mean, std, n_seeds)
│   │       ├── cv_scores_raw.csv                             # Full (N × seed) score matrix
│   │       ├── seed_argmax_hist.csv                          # Per-seed argmax N
│   │       ├── support.json                                  # {"n_features": N*, "seeds": {seed: [features…]}}
│   │       ├── curve.png                                     # mean±std curve + argmax histogram
│   │       └── FeatureCountSweep.pkl                         # Full sweep instance (FeatureCountSweep.load(path))
│   │
│   └── classifiers/
│       ├── ClassifierEnsemble_{CVName}.pkl                   # Bundled ClassifierEnsemble (all classifiers)
│       ├── ClassifierEnsemble_{CVName}.json                  # Registry of per-classifier paths
│       └── {ClassifierName}/{cv-slug}/                       # e.g. RandomForestClassifier/stratified-shuffle-split/
│           ├── models/{seed:05d}.pkl                         # One best_estimator_ per seed
│           ├── trained-model__{suffix}.json                  # Per-classifier trained-model registry (records with inline top-N features)
│           └── SeedEnsemble_{suffix}.pkl                     # Single-classifier SeedEnsemble
│
├── prediction/                                               # PredictionModel
│   ├── prediction.config.yaml                                # pm.save_config() — auto-written at end of forecast()
│   ├── tremor/tremor-matrix_*.csv                            # Forecast-grid tremor matrix (+ per_method/)
│   ├── features/
│   │   ├── features-label_{basename}_step-{N}-{unit}.csv     # Forecast window grid
│   │   ├── features-matrix_*.parquet                         # tsfresh matrix for the grid (Snappy Parquet)
│   │   └── extracted/                                        # Per-tremor-column tsfresh output
│   ├── results/
│   │   ├── {ClassifierName}/{seed:05d}.csv                   # Per-seed probability (save_seed_result=True)
│   │   └── forecast-results_{basename}.csv                   # Consensus + per-classifier forecast table
│   └── figures/forecast_{basename}.{png,pdf}                 # Forecast plot (forecast_{plot_start}_{plot_end} when both plot_*_date set)
│
├── evaluation/                                               # EvaluationModel
│   ├── training/                                             # When model.kind == "training"
│   │   ├── evaluation.config.yaml                            # em.save_config() — auto-written at end of evaluate()
│   │   ├── classifiers/{ClassifierName}/
│   │   │   ├── predictions/
│   │   │   │   ├── y_proba.csv                               # (n_samples, n_seeds) matrix
│   │   │   │   └── y_pred.csv                                # (n_samples, n_seeds) matrix
│   │   │   └── figures/
│   │   │       ├── aggregate/{plot_name}.{png,csv}           # plot_aggregate=True
│   │   │       └── {plot_name}/{seed:05d}.png                # plot_per_seed=True
│   │   ├── comparison/                                       # em.compare()
│   │   │   ├── metrics/ranking_*.csv
│   │   │   └── figures/
│   │   └── MetricsEnsemble.pkl                               # Optional, via me.save()
│   └── prediction/                                           # When model.kind == "prediction"
│       ├── evaluation.config.yaml                            # em.save_config() — auto-written at end of evaluate()
│       ├── labels/y_true.csv                                 # Built by EvaluationModel.build_label()
│       └── classifiers/{ClassifierName}/…                    # Same shape as training/
│
├── explanation/                                              # ExplanationModel
│   ├── training/                                             # When upstream model.kind == "training"
│   │   ├── explanation.config.yaml                           # xm.save_config() — auto-written at end of explain()
│   │   ├── classifiers/{ClassifierName}/
│   │   │   ├── ClassifierExplanation_{ClassifierName}.pkl    # Bundled SHAP payload
│   │   │   ├── shap_values/{seed:05d}.pkl                    # Per-seed shap.Explanation (save_per_seed=True)
│   │   │   └── figures/
│   │   │       ├── bar/{seed:05d}.png                        # plot_per_seed=True
│   │   │       ├── beeswarm/{seed:05d}.png                   # plot_per_seed=True
│   │   │       └── aggregate/                                # plot_aggregate=True
│   │   │           ├── bar.{png,csv}                         # frequency-weighted importance
│   │   │           └── beeswarm.{png,csv}                    # NaN-padded union beeswarm
│   │   └── eruptions/{YYYY-MM-DD}/                           # Per-eruption waterfall sibling
│   │       └── {ClassifierName}_{datetime}_seed={i}_index={j}.png
│   └── prediction/                                           # When upstream model.kind == "prediction"
│       ├── explanation.config.yaml                           # xm.save_config() — auto-written at end of explain()
│       └── (identical sub-tree)
│
│   # Cache pickles for the four cache-using stages live next to each
│   # stage's other outputs — no separate cache/ subtree:
│   #   training/{hash}.TrainingModel.pkl                     # Cached fitted TrainingModel
│   #   training/{hash}.TrainingModel.params.json             # Sidecar identity dump
│   #   prediction/{hash}.PredictionModel.pkl                 # Cached PredictionModel
│   #   prediction/{hash}.PredictionModel.params.json
│   #   evaluation/{kind}/{hash}.EvaluationModel.pkl          # Cached EvaluationModel
│   #   evaluation/{kind}/{hash}.EvaluationModel.params.json
│   #   explanation/{kind}/{hash}.ExplanationModel.pkl        # Cached ExplanationModel
│   #   explanation/{kind}/{hash}.ExplanationModel.params.json
│
├── forecast.config.yaml                                      # fm.save_config()
├── TrainingModel_{basename}.pkl                              # Optional, via fm.TrainingModel.save()
├── PredictionModel_{basename}.pkl                            # Optional, via fm.PredictionModel.save()
├── EvaluationModel_{basename}.pkl                            # Optional, via fm.EvaluationModel.save()
└── ExplanationModel_{basename}.pkl                           # Optional, via fm.ExplanationModel.save()
```

Where `basename` is typically `{start_date}_{end_date}` (training) or `{start_date}_{end_date}_ws-{window_size}` (prediction).

**`prefix_config` naming.** When `prefix_config` is set (on `ForecastModel` or any stage model), every stage config file gets a slugified discriminator before `.config`: `forecast.scenario-1.config.yaml`, `training.scenario-1.config.yaml`, `prediction.scenario-1.config.yaml`, `evaluation.scenario-1.config.yaml`, `explanation.scenario-1.config.yaml`. `label.config.yaml` is never prefixed.

---

## Slug Mappings

Folder slugs come from `ClassifierModel.slug_name` and `ClassifierModel.slug_cv_name`:

| Classifier key | Folder slug |
|----------------|-------------|
| `rf` | `random-forest-classifier` |
| `lite-rf` | `lite-random-forest-classifier` |
| `gb` | `gradient-boosting-classifier` |
| `xgb` | `xgb-classifier` |
| `svm` | `svc` |
| `lr` | `logistic-regression` |
| `nn` | `mlp-classifier` |
| `dt` | `decision-tree-classifier` |
| `knn` | `k-neighbors-classifier` |
| `nb` | `gaussian-nb` |
| `voting` | `voting-classifier` |

| CV strategy | Folder slug |
|-------------|-------------|
| `shuffle` | `shuffle-split` |
| `stratified` | `stratified-k-fold` |
| `shuffle-stratified` | `stratified-shuffle-split` |
| `timeseries` *(direct `ClassifierModel` only)* | `time-series-split` |

The classifier slugs above are still used for the `slug_name` / `slug_cv_name` properties, but the **per-classifier folders on disk use the unslugified class name** (`ClassifierModel.name`, e.g. `RandomForestClassifier`, `LiteRandomForestClassifier`, `XGBClassifier`) everywhere: `training/classifiers/{ClassifierName}/{cv-slug}/`, `prediction/results/{ClassifierName}/`, `evaluation/{kind}/classifiers/{ClassifierName}/`, and `explanation/{kind}/classifiers/{ClassifierName}/`. The CV slug is still used as the sub-folder under training and as the `features/{cv-slug}/` directory.

---

## Filename Conventions

The trained-model registry JSON and ensemble pickle share a single suffix scheme:

```
trained-model__{ClassifierName}_{CVName}_seeds-{N}_features-{K}.json
SeedEnsemble_{ClassifierName}_{CVName}_seeds-{N}_features-{K}.pkl
```

Example:

```
trained-model__RandomForestClassifier_StratifiedShuffleSplit_seeds-25_features-20.json
SeedEnsemble_RandomForestClassifier_StratifiedShuffleSplit_seeds-25_features-20.pkl
```

Each `trained-model__*.json` is a list of per-seed records:

```json
[
  {"random_state": 0, "features": ["f_0", "f_1", "..."], "model_filepath": ".../models/00000.pkl"},
  {"random_state": 1, "features": ["..."], "model_filepath": ".../models/00001.pkl"}
]
```

`SeedEnsemble.from_json` (or `SeedEnsemble.from_any`, which dispatches on extension) reads this file as the single source of truth for the seed bundle. The legacy `.csv` registry remains loadable via `SeedEnsemble.from_registry` so older training outputs still work.

The `ClassifierEnsemble` is named with the sklearn CV class name only (one ensemble holds every classifier):

```
ClassifierEnsemble_StratifiedShuffleSplit.pkl
ClassifierEnsemble_StratifiedShuffleSplit.json
```

Per-seed model files inside `classifiers/{ClassifierName}/{cv-slug}/models/` are zero-padded:

```
00000.pkl  00001.pkl  ...  00024.pkl
```

---

## Cache Layout

`BaseModel.save(identity)` writes content-addressed artefacts directly into each stage's own directory — no central `cache/` subtree:

```
training/
├── 3b7a98e6...c2.TrainingModel.pkl                 # joblib-pickled fitted TrainingModel
└── 3b7a98e6...c2.TrainingModel.params.json         # canonical identity dict (diff-friendly)

prediction/
├── 9c12d04f...88.PredictionModel.pkl
└── 9c12d04f...88.PredictionModel.params.json

evaluation/{training|prediction}/
├── f4e6ca90e31f.EvaluationModel.pkl                # joblib-pickled EvaluationModel (incl. MetricsEnsemble)
└── f4e6ca90e31f.EvaluationModel.params.json

explanation/{training|prediction}/
├── 4e6f2a31...77.ExplanationModel.pkl              # joblib-pickled ExplanationModel
└── 4e6f2a31...77.ExplanationModel.params.json
```

Standalone stage models only write these pickles when constructed with `save_model=True`. `ForecastModel` passes `save_model=use_cache`, so pipeline runs write them by default.

The `.params.json` is what was hashed to produce the filename. When `use_cache=True` 
and the next run computes the same identity, the `.pkl` is loaded instead of recomputed.

`fm.train(..., use_cache=True)`, `fm.predict(..., use_cache=True)`, `fm.evaluate(..., use_cache=True)`,
and `fm.explain(..., use_cache=True)` (all defaults) use the cache; flip any of them to
`False` to force a clean run of that stage. `use_cache` gates both the load and the write —
it is independent of `overwrite`, which additionally controls plot / per-classifier artefact
regeneration. In particular, `fm.train(overwrite=True)` and `fm.predict(overwrite=True)` still load
a matching pickle unless `use_cache=False` is passed too.

### Upgrading tsfresh

Version 0.7.0 requires `tsfresh>=0.22,<0.23`. tsfresh 0.22 changes how some features are calculated,
so its output is not interchangeable with output from 0.21:

- Corrected values: `sample_entropy`, `benford_correlation`, the kurtosis in `fft_aggregated`, and some
  cases of `ar_coefficient`, `spkt_welch_density` and `mean_n_absolute_max`.
- `mean_n_absolute_max` now produces three columns per tremor column instead of one, so feature
  selection can pick a different set.
- Feature columns are sorted alphabetically. Forecasting is not affected, because each seed selects its
  features by name.

**Neither the cache identity nor the feature-matrix filenames record the tsfresh version.** Results from
an older version are reused without a warning, and a model trained on old features will accept new ones.
After upgrading:

- **Use a new `output_dir` and train again.** This is the safest option.
- To reuse the same directory, delete its `training/`, `prediction/`, `evaluation/` and `explanation/`
  folders first. For a scenario sweep, delete the scenario's folder instead.
- Do not rely on `overwrite=True` alone (see above). Adding `use_cache=False` gives a clean run, but
  leaves the old pickles on disk, where a later run with `use_cache=True` can load them.
- Do not compare scores between runs made with different tsfresh versions.

Tremor CSVs under `tremor/` do not depend on tsfresh and can be kept.

---

## Scenarios Layout

`ForecastModelScenario.run()` (driven by `forecast-scenario.py`) passes a per-scenario `output_dir` into each stage, so artefacts land at:

```
output/
└── {nslc}/
    ├── tremor/                                # produced ONCE outside the loop, shared
    ├── forecast.scenario-1.config.yaml        # fm.save_config() per scenario (prefix_config = slug)
    ├── forecast.scenario-2.config.yaml
    └── scenarios/                             # ForecastModelScenario(scenarios_dir="scenarios")
        ├── scenarios.json                     # manifest of every Scenario dict
        ├── scenario-1/
        │   ├── training/...                   # incl. training.scenario-1.config.yaml + cache pickle
        │   ├── prediction/...                 # incl. results/forecast-results_*.csv
        │   ├── evaluation/prediction/...
        │   ├── evaluation/training/...        # when shared_evaluation(model=[..., "training"])
        │   ├── explanation/prediction/...
        │   └── explanation/training/...       # when shared_explanation(model=[..., "training"])
        ├── scenario-2/
        ...
        └── scenario-9/
```

Each scenario directory mirrors the stage sub-trees of a `{station_dir}`, rooted at 
`output/{nslc}/{scenarios_dir}/{slug}/` instead of `output/{nslc}/`. 
Slugify is from `utils/formatting.py:slugify`: `"Scenario 1"` → `scenario-1`. 
`ForecastModelScenario.run()` also sets `fm.prefix_config = slug` per scenario, which is why every stage config carries the scenario suffix.

The shared `tremor/` at the top means re-running scenarios never recomputes 
tremor - only the train/predict/evaluate legs are repeated.

---

## What Lives Where - Cheat Sheet

| You want to inspect... | Look here |
|------------------------|-----------|
| The merged tremor CSV | `tremor/tremor-interpolated_{nslc}_{start}-{end}.csv` |
| Per-day tremor plots | `tremor/figures/` |
| The features tsfresh extracted | `training/features/{cv}/features-matrix_*.parquet` |
| Per-seed feature picks | `training/features/{cv}/seed/{seed:05d}.csv` |
| Raw per-seed picks concatenated | `training/features/{cv}/significant_features.csv` |
| Full ranked feature list (all features, with `alias` + `description`) | `training/features/{cv}/top_features.csv` |
| The aggregated top-N features (with `alias` + `description`) | `training/features/{cv}/top_{N}_features.csv` |
| Alias ↔ canonical mapping for a ranked CSV or DataFrame | `load_feature_aliases(source)` — see the [Feature Alias Utilities](API-Reference#feature-alias-utilities) API section |
| Backfill `alias` + `description` onto a legacy ranked CSV | `update_top_features_csv(csv_path)` — same section, `overwrite=True` to refresh |
| ⚠ Experimental — post-hoc sweep results | `training/features/{cv}/sweep/{mode}/{classifier-name}/` |
| Training labels + label config | `training/labels/label_*.csv`, `training/labels/label.config.yaml` |
| Windowed tremor matrix | `training/tremor/tremor-matrix_*.csv` (and `prediction/tremor/`) |
| Individual trained models | `training/classifiers/{ClassifierName}/{cv-slug}/models/{seed:05d}.pkl` |
| The single-classifier ensemble | `training/classifiers/{ClassifierName}/{cv-slug}/SeedEnsemble_*.pkl` |
| The all-classifiers ensemble | `training/classifiers/ClassifierEnsemble_{CVName}.pkl` |
| Forecast grid + features | `prediction/features/` |
| Per-seed forecast probabilities | `prediction/results/{ClassifierName}/{seed:05d}.csv` |
| Combined forecast CSV (consensus + per-classifier) | `prediction/results/forecast-results_{basename}.csv` |
| Forecast PNG/PDF | `prediction/figures/forecast_{basename}.{png,pdf}` |
| Per-seed probability matrix | `evaluation/{kind}/classifiers/{Clf}/predictions/y_proba.csv` |
| Per-seed prediction matrix | `evaluation/{kind}/classifiers/{Clf}/predictions/y_pred.csv` |
| Aggregate metric plots + sidecar CSV | `evaluation/{kind}/classifiers/{Clf}/figures/aggregate/{plot}.{png,csv}` |
| Per-seed metric plots | `evaluation/{kind}/classifiers/{Clf}/figures/{plot}/{seed:05d}.png` |
| Comparison ranking CSV | `evaluation/{kind}/comparison/metrics/ranking_*.csv` |
| Bundled SHAP per classifier | `explanation/{kind}/classifiers/{Clf}/ClassifierExplanation_{Clf}.pkl` |
| Per-seed SHAP explanations | `explanation/{kind}/classifiers/{Clf}/shap_values/{seed:05d}.pkl` |
| Per-seed bar / beeswarm plots | `explanation/{kind}/classifiers/{Clf}/figures/{bar,beeswarm}/{seed:05d}.png` |
| Aggregate SHAP bar / beeswarm + sidecar CSV | `explanation/{kind}/classifiers/{Clf}/figures/aggregate/{bar,beeswarm}.{png,csv}` |
| Per-eruption waterfall plots | `explanation/{kind}/eruptions/{YYYY-MM-DD}/{Clf}_*.png` |
| Cache identity (diff-friendly) | `{stage_dir}/{hash}.{ClassName}.params.json` |
| Replayable pipeline config | `forecast.config.yaml` |
| Standalone training config | `training/training.config.yaml` |
| Standalone prediction config | `prediction/prediction.config.yaml` |
| Standalone evaluation config | `evaluation/{kind}/evaluation.config.yaml` |
| Standalone explanation config | `explanation/{kind}/explanation.config.yaml` |
