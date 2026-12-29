# eruption-forecast

[![Version](https://img.shields.io/pypi/v/eruption-forecast?label=version)](https://pypi.org/project/eruption-forecast/)
[![Python](https://img.shields.io/pypi/pyversions/eruption-forecast?label=python)](https://pypi.org/project/eruption-forecast/)
[![License](https://img.shields.io/pypi/l/eruption-forecast?label=license)](https://pypi.org/project/eruption-forecast/)
[![Status](https://img.shields.io/badge/status-active%20development-orange)](https://github.com/martanto/eruption-forecast)
[![Downloads](https://static.pepy.tech/personalized-badge/eruption-forecast?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLUE&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/eruption-forecast)

Process raw seismic tremor, extract time-series features, train multi-seed classifier ensembles, and produce probabilistic volcanic eruption forecasts. Forked from [ddempsey/whakaari](https://github.com/ddempsey/whakaari) and substantially extended.

![Forecast example — Scenario 8, rolling 6h window, prediction 2025-07-27 to 2025-08-22](https://raw.githubusercontent.com/martanto/eruption-forecast/master/assets/forecast_2025-07-27_2025-08-22.png)

## Interactive training guides

Pipeline Atlas in `app/` includes linked teaching routes: `/labelling`, the Training Guideline (`/seed-ensemble`, `/features-matrix`, `/random-under-sampler`, `/feature-selection`, `/grid-cv` and `/classifier-ensemble`; the Training link opens `/seed-ensemble`) and `/prediction`. Follow a majority-class draw, per-seed fitting and equal-weight classifier consensus using synthetic examples. The random undersampling page explains `sampling_strategy=0.75` with a worked class-count example; the feature-selection page adds a synthetic-data explainer for the two-sample Kolmogorov–Smirnov test, Fisher's exact test (with a worked C(n, r) calculation) and the Benjamini–Yekutieli false discovery rate correction; the ensemble pages include their supplied reference images. Formulas are typeset with [KaTeX](https://katex.org/) through the shared `MathExpr` / `MathText` components, and the wording follows standard seismological, machine-learning and statistical terminology (for example, false positives and false negatives, inter-seed standard deviation, window step). See [Training walkthroughs](wiki/Training-Walkthroughs.md) and [Architecture Explorer](wiki/Architecture-Explorer.md) for content and local launch instructions.

## References and Acknowledgments

> Dempsey, D. E., Cronin, S. J., Mei, S., & Kempa-Liehr, A. W. (2020). Automatic precursor recognition and real-time forecasting
> of sudden explosive volcanic eruptions at Whakaari, New Zealand. Nature Communications, 11(1), 1–8. https://doi.org/10.1038/s41467-020-17375-2
> This model implements a time series feature engineering and classification workflow that issues eruption alerts
> based on real-time tremor data. https://github.com/ddempsey/whakaari

> Ardid, A., Dempsey, D., Caudron, C., Cronin, S., Kennedy, B., Girona, T., Roman, D., Miller, C., Potter,
> S., Lamb, O. D., Martanto, A., Cubuk-Sabuncu, Y., Cabrera, L., Ruiz, S., Contreras, R., Pacheco, J., Mora,
> M. M., & De Angelis, S. (2025). Ergodic seismic precursors and transfer learning for short term eruption
> forecasting at data scarce volcanoes. Nature Communications , 16(1), 1–12. https://doi.org/10.1038/s41467-025-56689-x

> Ardid, A., Dempsey, D., Caudron, C., & Cronin, S. (2022). Seismic precursors to the Whakaari 2019 phreatic eruption
> are transferable to other eruptions and volcanoes. Nature Communications, 13(1), 2002. https://doi.org/10.1038/s41467-022-29681-y

> Endo, E. T., & Murray, T. L. (1991). Real-time Seismic Amplitude Measurement (RSAM):
> a volcano monitoring and prediction tool. Bulletin of Volcanology, 53, 533–545.

> Caudron, C., et al., 2019, Change in seismic attenuation as a long-term precursor of
> gas-driven eruptions: Geology, https://doi.org/10.1130/G46107.1

> Rey-Devesa, P., Prudencio, J., Benítez, C., Bretón, M., Plasencia, I., León, Z., Ortigosa,
> F., Gutiérrez, L., Arámbula-Mendoza, R., & Ibáñez, J. M. (2023).
> Tracking volcanic explosions using Shannon entropy at Volcán de Colima.
> Scientific Reports, 13(1), 1–11. https://doi.org/10.1038/s41598-023-36964-x

> Christ, M., Braun, N., Neuffer, J., & Kempa-Liehr, A. W. (2018). Time Series FeatuRe Extraction on basis of
> Scalable Hypothesis tests (tsfresh – A Python package). Neurocomputing, 307, 72–77. https://doi.org/10.1016/j.neucom.2018.03.067

> Lei, Y., & Wu, Z. (2020). Time series classification based on statistical features.
> Eurasip Journal on Wireless Communications and Networking, 2020(1). https://doi.org/10.1186/s13638-020-1661-4

> Chardot, L., Jolly, A. D., Kennedy, B. M., Fournier, N., & Sherburn, S. (2015). Using
> volcanic tremor for eruption forecasting at White Island volcano (Whakaari), New Zealand.
> Journal of Volcanology and Geothermal Research, 302, 11–23.
> https://doi.org/10.1016/j.jvolgeores.2015.06.001

> Time-series feature analysis and eruption forecasting for volcano data. Successor package to Whakaari.
> This model implements a time series feature engineering and classification workflow that issues eruption
> alerts based on real-time tremor data. https://github.com/ddempsey/puia

## Important Disclaimers

**This software is intended for research purposes only.**

1. **Probabilistic Predictions**: This eruption forecast model provides probabilistic predictions of future volcanic activity, NOT deterministic guarantees. Predictions should be interpreted as likelihood estimates based on historical seismic patterns.

2. **No Guarantee of Accuracy**: This model is **not guaranteed to predict every future eruption**. Volcanic systems are complex and can exhibit unexpected behavior. False negatives (missed eruptions) and false positives (false alarms) are possible.

3. **Software Limitations**: This software is **not guaranteed to be free of bugs or errors**. Users should validate results independently and use this tool as one component of a comprehensive volcano monitoring strategy.

4. **Not for Operational Use**: This package is a research tool and should not be used as the sole basis for public safety decisions, evacuation orders, or emergency response without expert volcanological assessment.

5. **Expert Interpretation Required**: Results should always be interpreted by qualified volcanologists familiar with the specific volcano being monitored.

**Always consult with local volcano observatories and follow official warnings from government agencies.**

---

## Table of Contents
- [References and Acknowledgments](#references-and-acknowledgments)
- [Features](#features)
- [Package Architecture](#package-architecture)
- [Pipeline Overview](#pipeline-overview)
- [Installation](#installation)
- [Data Sources](#data-sources)
- [Quick Start](#quick-start)
- [Common Patterns](#common-patterns)
- [Supported Classifiers](#supported-classifiers)
- [Cross-Validation Strategies](#cross-validation-strategies)
- [Output Directory Structure](#output-directory-structure)
- [Requirements](#requirements)
- [Development](#development)
- [Contributing](#contributing)
- [License](#license)

**Detailed documentation** — the wiki at https://github.com/martanto/eruption-forecast/wiki is the single source of truth (also mirrored under [`wiki/`](wiki/)):

- [Getting Started](wiki/Getting-Started.md) — Prerequisites, install, dev commands
- [Pipeline Walkthrough](wiki/Pipeline-Walkthrough.md) — Research (`main.py`) + Scenarios (`forecast-scenario.py`) workflows
- [Training Workflow](wiki/Training-Workflow.md) — Classifiers, CV strategies, imbalance handling
- [Prediction Workflow](wiki/Prediction-Workflow.md) — Forecast outputs and consensus probabilities
- [Evaluation Workflow](wiki/Evaluation-Workflow.md) — `MetricsEnsemble`, `ClassifierComparator`
- [Explanation Workflow](wiki/Explanation-Workflow.md) — `ExplanationModel`, `ExplainerEnsemble`, per-seed SHAP
- [Configuration](wiki/Configuration.md) — YAML save/replay, Telegram notifications, logging
- [Visualization](wiki/Visualization.md) — Plot catalog and output paths
- [Output Structure](wiki/Output-Structure.md) — Full directory tree
- [Architecture](wiki/Architecture.md) — Package layout and class relationships
- [API Reference](wiki/API-Reference.md) — Every public class with parameter tables
- [Interactive architecture guide](#interactive-architecture-guide)
  - [Deploy Pipeline Atlas to GitHub Pages](#deploy-pipeline-atlas-to-github-pages)
- [Feature Count Sweep](wiki/Feature-Count-Sweep.md) — ⚠ Experimental — post-hoc `top_n_features` diagnostic (`FeatureCountSweep`, `sweep_feature_count`)

---

## Interactive architecture guide

Pipeline Atlas in `app/` is a local, read-only React + TypeScript guide to the implemented pipeline. Explore numbered stages, inspect bundled source excerpts and caveats, compare five scenario timelines, or follow a guided tour. The guide does not run the forecasting pipeline.

With Node.js 22.12+ installed:

```sh
cd app
npm ci --legacy-peer-deps
npm run dev
```

To build the static site for deployment, run from `app/`:

```sh
npm run build
```

Vite writes the deployable files to `app/dist/`. You can preview that production build locally with `npx vite preview` (also from `app/`). Deploy the contents of `app/dist/` to any static host; the guide does not need the Python forecasting backend.

See [Architecture Explorer](wiki/Architecture-Explorer.md) for navigation, validation commands and the source-review workflow. `npm run validate:sources` flags stale fingerprints; content updates still require human review.

### Deploy Pipeline Atlas to GitHub Pages

To publish at **https://martanto.github.io/eruption-forecast/**, deploy the complete `app/dist/` directory, including the generated `index.html` and assets. The source `app/index.html` needs Vite's build step before it can be served.

1. Add `base: "/eruption-forecast/"` to the existing `defineConfig` object in `app/vite.config.ts`:

   ```ts
   export default defineConfig({
     base: "/eruption-forecast/",
     // Keep the existing plugins, aliases and other configuration.
   });
   ```

   The router already uses Vite's `BASE_URL` as its basename. Query links such as `/eruption-forecast/?view=pipeline&node=tremor` use the same page.

2. In the GitHub repository, open **Settings → Pages → Build and deployment** and set **Source** to **GitHub Actions**.

3. Create `.github/workflows/pages.yml` with the following content. Replace `main` with the branch you want to publish if it has a different name. That branch must contain `app/`, `wiki/` and the referenced `assets/` files.

   ```yaml
   name: Deploy Pipeline Atlas

   on:
     push:
       branches: [main]
     workflow_dispatch:

   permissions:
     contents: read
     pages: write
     id-token: write

   concurrency:
     group: pages
     cancel-in-progress: true

   jobs:
     deploy:
       runs-on: ubuntu-latest
       environment:
         name: github-pages
         url: ${{ steps.deployment.outputs.page_url }}
       steps:
         - uses: actions/checkout@v4

         - uses: actions/setup-node@v4
           with:
             node-version: 22
             cache: npm
             cache-dependency-path: app/package-lock.json

         - run: npm ci --legacy-peer-deps
           working-directory: app

         - run: npm run build
           working-directory: app

         - uses: actions/configure-pages@v5

         - uses: actions/upload-pages-artifact@v3
           with:
             path: app/dist

         - name: Deploy
           id: deployment
           uses: actions/deploy-pages@v4
   ```

4. Commit and push the configuration and workflow to the publishing branch. Check the **Actions** tab for the deployment result, then open **https://martanto.github.io/eruption-forecast/**.

For a local preview with the deployment base path, run `npm run build` followed by `npx vite preview` from `app/`, then open the printed local URL with `/eruption-forecast/` appended. If the deployed page cannot load JavaScript or CSS, confirm that `base` matches the repository path and that the workflow uploads all of `app/dist/`.

References: [Vite: GitHub Pages deployment](https://vite.dev/guide/static-deploy.html#github-pages) and [GitHub: configuring a publishing source](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).

## Features

- **Tremor Calculation** — RSAM, DSAR, and Shannon Entropy across configurable frequency bands, from SDS archives or FDSN web services (with transparent local caching).
- **Label Building** — Standard sliding-window (`LabelBuilder`) or per-eruption (`DynamicLabelBuilder`) generation from known eruption dates.
- **Feature Extraction** — tsfresh feature engineering on windowed tremor matrices, with FDR-controlled selection (tsfresh statistical filter; RandomForest permutation importance available as an alternative).
- **Multi-seed Training** — 11 classifier families (`rf`, `gb`, `xgb`, `svm`, `lr`, `nn`, `dt`, `knn`, `nb`, `voting`, `lite-rf`), three CV strategies, automatic imbalance handling, and per-seed `GridSearchCV`.
- **Ensemble Packaging** — `SeedEnsemble` bundles every seed for one classifier; `ClassifierEnsemble` bundles multiple classifiers; both implement the sklearn `BaseEstimator + ClassifierMixin` interface. Each exposes a `.features` attribute — a sorted union of the features actually used by at least one seed (per-classifier on `SeedEnsemble`, across every registered classifier on `ClassifierEnsemble`) — populated eagerly by every factory. `SeedEnsemble` additionally caches per-seed `(n_samples, n_seeds)` probability / prediction matrices on `.probabilities` / `.predictions` during `predict_with_uncertainty` (via `save_matrices`, which also writes them to Parquet); `load_matrices(probabilities_path, predictions_path)` rehydrates them from those Parquet files after a bare pickle reload without re-running prediction.
- **Probabilistic Forecasting** — `PredictionModel` produces per-seed, per-classifier, and consensus probabilities with uncertainty bands over an unlabelled window grid.
- **Evaluation + Comparison** — `EvaluationModel` runs metrics over a training or prediction reuse mode; `MetricsEnsemble` persists `(n_samples, n_seeds)` `y_proba` / `y_pred` matrices and keeps per-seed metric tables in memory; `ClassifierComparator` ranks classifiers head-to-head.
- **Model Explanation** — `ExplanationModel` produces per-seed SHAP explanations over the fitted ensemble via `ExplainerEnsemble` (tree classifiers only — RF / `lite-rf` / GB / XGB). Outputs include per-classifier `ClassifierExplanation_*.pkl`, per-seed bar / beeswarm plots, and per-eruption highest-probability waterfall plots.
- **Feature Alias Utilities** — the aggregated `top_features.csv` / `top_{N}_features.csv` / `common_top_features.csv` now carry `frequency` (per-seed selection count; renamed from `score`), a rank-based `alias` (`ft_1`, `ft_2`, …), and a plain-English `description` for every row. Helpers: `humanize_feature_name(name, freq_bands=None)`, `load_feature_aliases(source)`, `update_top_features_csv(csv_path)` for legacy backfill; the cross-scenario heatmaps accept `label_style="alias"`.
- **Content-Addressable Caching** — `TrainingModel`, `PredictionModel`, `EvaluationModel`, and `ExplanationModel` cache their state next to each stage's other outputs (`{stage_dir}/{hash}.{ClassName}.pkl` + `.params.json` sidecar) so repeated runs with identical kwargs short-circuit. Every `fm.<stage>(..., use_cache=True)` call is on by default.
- **Config Round-Trip** — `fm.save_config()` → YAML → `ForecastModel.from_config(path).run()` replays a full pipeline. Every stage model (`TrainingModel`, `PredictionModel`, `EvaluationModel`, `ExplanationModel`) also auto-saves its own per-stage `*.config.yaml` at the end of `fit()` / `forecast()` / `evaluate()` / `explain()`, and `LabelBuilder.build()` writes a `label.config.yaml` (`LabelConfig`) next to its label CSV. Set `prefix_config="scenario 1"` to namespace every config file (`training.scenario-1.config.yaml`, …) when several runs share one directory.
- **Multi-Scenario Sweeps** — `ForecastModelScenario` runs `calculate()` once, then loops `train → predict → evaluate → explain` over a list of `Scenario` dicts, writing each into its own `scenarios/{slug}/` directory. Evaluation and explanation can cover the training and prediction models in the same sweep (`model=["prediction", "training"]`).
- **Telegram Notifications** — `@notify` / `@timer` decorators + fluent `TelegramNotification` client (`send_message` / `send_document` / `send_photo` / `send_media_group`) for success/error messages and file attachments.
- **Multi-processing** — `n_jobs` (outer seed workers) × `n_grids` (inner `GridSearchCV` workers) parallelism, capped so the product never exceeds `total_cpu` (which is `cpu_count() - 2` with a floor of 1, so the OS keeps 2 free cores). tsfresh's `FeatureSelector` is pinned to `n_jobs=1` whenever the outer loop is parallel to avoid `multiprocessing.Pool` oversubscription.

## Package Architecture

```
src/eruption_forecast/
├── __init__.py, logger.py, data_container.py
├── config/        base_config, forecast_config, training_config,
│                  prediction_config, evaluation_config,
│                  explanation_config, label_config, constants
├── dataclass/     station_data, classifier_ensemble_summary,
│                  classifier_explanation
├── decorators/    notify, timer
├── notification/  telegram
├── ensemble/      base_ensemble, seed_ensemble, classifier_ensemble,
│                  metrics_ensemble, explainer_ensemble
├── features/      tremor_matrix_builder, features_builder, feature_selector,
│                  feature_count_sweep, constants
├── label/         label_builder, dynamic_label_builder, label_data, constants
├── model/         base_model, forecast_model, forecast_model_scenario,
│                  training_model, prediction_model, evaluation_model,
│                  explanation_model, classifier_model, classifier_comparator,
│                  constants
├── plots/         styles, tremor_plots, feature_plots, forecast_plots,
│                  evaluation_plots, explanation_plots, label_plots
├── sources/       base, sds, fdsn
├── tremor/        calculate_tremor, rsam, dsar, shannon_entropy, tremor_data
└── utils/         array, benchmark, dataframe, date_utils, feature_utils,
                   formatting, ml, pathutils, validation, window
```

> Full directory tree, class relationships, and per-component details: [wiki/Architecture.md](wiki/Architecture.md)

## Pipeline Overview

```
        ┌──────────────┐     ┌────────────────────┐    ┌─────────────────┐
        │  Seismic     │     │  CalculateTremor   │    │   TremorData    │
        │  archive     │ ──► │  rsam/dsar/        │ ─► │  (CSV wrapper)  │
        │  (SDS|FDSN)  │     │  entropy + bands   │    │                 │
        └──────────────┘     └────────────────────┘    └────────┬────────┘
                                                                │
        ┌─────────── feature pipeline ──────────────────────────┴─────┐
        │   LabelBuilder / DynamicLabelBuilder                        │
        │   → TremorMatrixBuilder → FeaturesBuilder (tsfresh)         │
        │   → FeatureSelector (tsfresh FDR + RF importance)           │
        └────────────────────────────┬────────────────────────────────┘
                                     ▼
                       ┌────────────────────────┐
                       │     TrainingModel      │
                       │   build_label →        │
                       │   extract_features →   │
                       │   fit (N seeds × M cv) │
                       └──┬───────────────────┬─┘
                          │                   │
                          ▼                   ▼
                ┌────────────────┐    ┌────────────────────────┐
                │ SeedEnsemble × │ ─► │   ClassifierEnsemble   │
                │ N classifiers  │    │  (all SeedEnsembles)   │
                └────────────────┘    └──────────┬─────────────┘
                                                 │
                                                 ▼
                                  ┌──────────────────────────────┐
                                  │      PredictionModel         │
                                  │  build_label →               │
                                  │  extract_features →          │
                                  │  forecast (per-seed proba)   │
                                  └──────────┬───────────────────┘
                                             │
            ┌────────────────────────────────┴──────────────────────┐
            ▼                                                       ▼
   ┌──────────────────────┐                          ┌────────────────────────┐
   │   EvaluationModel    │                          │  forecast-results_     │
   │  training | predict  │  ── MetricsEnsemble ──►  │  *.csv + forecast      │
   │                      │                          │  PNG/PDF               │
   └──────────┬───────────┘                          └────────────────────────┘
              │ writes (n_samples × n_seeds) y_proba / y_pred CSVs
              │
              ▼
   ┌──────────────────────┐
   │ ClassifierComparator │   ranking_*.csv + comparison figures
   └──────────────────────┘

   ┌──────────────────────────────────────────────────────────────┐
   │     ExplanationModel    (BaseModel)                          │
   │     ExplainerEnsemble                                        │
   │       ── per-seed shap.TreeExplainer (RF / lite-rf / GB /XGB)│
   │       ── ClassifierExplanation.pkl per classifier            │
   │       ── per-seed bar + beeswarm, per-eruption waterfall     │
   └──────────────────────────────────────────────────────────────┘
```

`ForecastModel.calculate() → train() → predict() → evaluate() → explain()` is the fluent entry point. Each stage caches and persists, so a repeated run with identical kwargs short-circuits via the on-disk cache.

## Installation

This project uses [uv](https://docs.astral.sh/uv/) as the package manager.

```bash
# Clone the repository
git clone https://github.com/martanto/eruption-forecast.git
cd eruption-forecast

# Install dependencies
uv sync

# Install with dev dependencies (ruff, ty, pytest)
uv sync --group dev
```

## Data Sources

The package reads seismic data from two sources, both routed through `CalculateTremor`.

### SDS — SeisComP Data Structure

SDS is the layout used by [SeisComP](https://www.seiscomp.de/) to store waveform data portably. See the [official specification](https://www.seiscomp.de/seiscomp3/doc/applications/slarchive/SDS.html) for full details.

**Directory layout:**

```
<sds_dir>/
└── YEAR/
    └── NET/
        └── STA/
            └── CHAN.TYPE/
                └── NET.STA.LOC.CHAN.TYPE.YEAR.DAY
```

**Example** for network `VG`, station `OJN`, channel `EHZ`, day 075 of 2025:

```
/data/
└── 2025/
    └── VG/
        └── OJN/
            └── EHZ.D/
                └── VG.OJN.00.EHZ.D.2025.075
```

| Field | Description | Example |
|-------|-------------|---------|
| `YEAR` | Four-digit year | `2025` |
| `NET` | Network code | `VG` |
| `STA` | Station code | `OJN` |
| `CHAN` | Channel code | `EHZ` |
| `LOC` | Location code (may be empty) | `00` |
| `TYPE` | Data type (`D` = waveform data) | `D` |
| `DAY` | Three-digit day-of-year | `075` |

Files are miniSEED format.

### FDSN — Web Service

FDSN downloads waveform data from any FDSN-compatible web service (IRIS, GEOFON, etc.) and caches it locally as SDS miniSEED, so subsequent runs skip the network.

```python
from eruption_forecast import ForecastModel

fm = ForecastModel(station="OJN", channel="EHZ", network="VG", location="00").calculate(
    start_date="2025-01-01", end_date="2025-01-31",
    source="fdsn", client_url="https://service.iris.edu",
)
```

> SDS vs FDSN read-path diagram and adapter internals: [wiki/Data-Sources.md](wiki/Data-Sources.md)

---

## Quick Start

End-to-end pipeline from raw seismic data to forecast — train on Jan–Jul, predict Jul–Aug, evaluate against known eruption dates.

```python
from eruption_forecast import ForecastModel

fm = ForecastModel(
    station="OJN",
    channel="EHZ",
    network="VG",
    location="00",
    day_to_forecast=2,           # look-ahead window in days
    root_dir="/path/to/project",
    prefix_config=None,          # slugified discriminator inserted into every stage's *.config filename — set (e.g. "scenario 1") to share one station_dir across scenarios without clobbering
    n_jobs=4,
    verbose=True,
)

(
    fm.calculate(
        start_date="2025-01-01", end_date="2025-08-31",
        source="sds", sds_dir="/path/to/sds",
        methods=["rsam", "dsar", "entropy"],
        plot_daily=True, save_plot=True,
    )
    .train(
        start_date="2025-01-01", end_date="2025-07-26",
        eruption_dates=[
            "2025-03-20",
            "2025-04-22",
            "2025-05-18",
            "2025-06-17",
            "2025-07-07",
        ],
        window_step=6, window_step_unit="hours",
        classifiers=["lite-rf", "rf", "gb", "xgb"],
        cv_strategy="shuffle-stratified",
        cv_splits=5,
        seeds=25,
        top_n_features=20,
        select_tremor_columns=["rsam_f2", "rsam_f3", "rsam_f4", "dsar_f3-f4", "entropy"],
        resample_method="auto",
        use_cache=True,
    )
    .predict(
        start_date="2025-07-27", end_date="2025-08-22",
        window_step=10, window_step_unit="minutes",
        plot_threshold=0.7,
        plot_pdf=True,
        use_features_from="all",       # "all" (default — every tsfresh feature) | "training" (narrow to features any seed picked during train()) | "files" (skip tsfresh; requires features_matrix_path + label_features_csv)
        enable_segments_plot=False,    # True overlays a training/prediction window strip above the forecast panels
        plot_start_date=None,          # optional x-axis crop of the forecast plot (inference window is unchanged)
        plot_end_date=None,            # when both are set, the plot file is renamed forecast_{start}_{end}
    )
    .evaluate(
        model="prediction",
        eruption_dates=["2025-08-02"],   # falls back to train() dates when omitted
        plot_aggregate=True,
    )
    .explain(
        model="prediction",
        eruption_dates=["2025-08-02"],   # falls back to train() dates when omitted
        plot_per_seed=True,
        plot_aggregate=True,             # per-classifier aggregate bar + beeswarm
        max_display=20,
    )
)

# Pipeline outputs
print(fm.results)                         # forecast DataFrame
print(fm.evaluation_results)              # per-classifier per-seed metrics
print(fm.ExplanationModel.explanations)   # list[ClassifierExplanation]
print(fm.TrainingModel.classifier_ensemble_path)
```

**What this pipeline does:**

1. **Calculate tremor** — RSAM, DSAR, and Shannon Entropy from raw seismic, with outlier removal and daily plots.
2. **Train** — build labels around the 5 eruption dates, extract tsfresh features over a 6-hour window grid, fit 25 seeds × 4 classifiers under stratified-shuffle CV with `"auto"` imbalance handling.
3. **Predict** — apply the bundled `ClassifierEnsemble` to a fresh 10-minute window grid over the forecast period and emit per-classifier + consensus probabilities.
4. **Evaluate** — score the forecast against the held-out eruption date by writing `(n_samples, n_seeds)` `y_proba` / `y_pred` matrices per classifier and aggregate metric plots; cross-classifier ranking via `ClassifierComparator`.
5. **Explain** — produce per-seed SHAP explanations for the tree classifiers in the ensemble, bundled into `ClassifierExplanation_*.pkl` per classifier and rendered as per-seed bar / beeswarm, per-classifier aggregate bar / beeswarm (NaN-padded union feature space), and per-eruption waterfall plots.

See [`main.py`](main.py) for the full single-run example and [`forecast-scenario.py`](forecast-scenario.py) for the packaged `ForecastModelScenario` multi-scenario orchestrator.

> Full per-stage guide: [wiki/Pipeline-Walkthrough.md](wiki/Pipeline-Walkthrough.md)

---

## Common Patterns

### Use FDSN instead of a local SDS archive

```python
fm.calculate(
    start_date="2025-01-01", end_date="2025-01-31",
    source="fdsn",
    client_url="https://service.iris.edu",
)
# Downloaded miniSEED is cached locally as SDS so subsequent runs skip the network.
```

### Skip tremor calculation when the CSV already exists

`TrainingModel` and `PredictionModel` both accept either a `pd.DataFrame` or a tremor CSV path directly — handy when iterating on training kwargs without re-running `calculate()`.

```python
from eruption_forecast import TrainingModel

tm = (
    TrainingModel(
        tremor_data="output/VG.OJN.00.EHZ/tremor/VG.OJN.00.EHZ_2025-01-01_2025-08-31.csv",
        start_date="2025-01-01", end_date="2025-07-26",
        classifiers=["rf", "xgb"],
        eruption_dates=["2025-03-20"],
        window_size=2,
        top_n_features=20,
    )
    .build_label(window_step=6, window_step_unit="hours")
    .extract_features(select_tremor_columns=["rsam_f2", "rsam_f3", "dsar_f3-f4", "entropy"])
    .fit(seeds=25, resample_method="auto", plot_features=True)
)
```

### Reuse curated features (skip full tsfresh re-extraction)

Once a `TrainingModel` run has persisted its `features-matrix-dt_*.parquet` (DatetimeIndex-first) and `top_{N}_features.csv`, two shortcuts let later runs reuse that work:

```python
# Reuse features (fastest — tremor matrix unchanged)
(
    TrainingModel(...)
    .load_features(
        select_features="output/.../training/features/.../top_20_features.csv",
    )
    .fit(seeds=25)
)

# Or re-run tsfresh on the curated columns only
(
    TrainingModel(...)
    .build_label(window_step=6, window_step_unit="hours")
    .extract_features(
        select_features="output/.../training/features/.../top_20_features.csv",
    )
    .fit(seeds=25)
)
```

`select_features` accepts a CSV path or an explicit `list[str]` of fully-qualified tsfresh feature names. Per-seed selection inside `fit()` still runs; when the curated list is already ≤ `top_n_features`, it's effectively a no-op.

### Forecast from a saved `ClassifierEnsemble`

```python
from eruption_forecast import PredictionModel

pm = (
    PredictionModel(
        model="output/.../training/classifiers/ClassifierEnsemble_StratifiedShuffleSplit.pkl",
        tremor_data="output/.../tremor/VG.OJN.00.EHZ_2025-01-01_2025-08-31.csv",
        start_date="2025-07-27", end_date="2025-08-22",
        window_size=2,
    )
    .build_label(window_step=10, window_step_unit="minutes")
    .extract_features()
)
results = pm.forecast(plot_threshold=0.7, plot_pdf=True)
```

`PredictionModel(model=...)` also accepts a live `ClassifierEnsemble` / `SeedEnsemble`, a `ClassifierEnsemble.json`, a `SeedEnsemble_*.pkl`, or a trained-model registry CSV — resolved via `ClassifierEnsemble.from_any(...)`.

### Evaluate from a saved `.pkl`

```python
from eruption_forecast import EvaluationModel

em = EvaluationModel.from_file(
    "output/.../PredictionModel_2025-07-27_2025-08-22.pkl",
    eruption_dates=["2025-08-02"],   # required for prediction reuse
)
metrics = em.evaluate(plot_aggregate=True)
comparator = em.compare()
print(comparator.get_ranking())
```

### Save and replay the pipeline configuration

`fm.evaluate(...)` auto-calls `save_config()`. Call it manually at earlier stages to checkpoint partial runs.

```python
fm.save_config()                       # → {station_dir}/forecast.config.yaml
fm.save_config(fmt="json")             # → forecast.config.json

# Replay
fm2 = ForecastModel.from_config("output/VG.OJN.00.EHZ/forecast.config.yaml")
fm2.run()                              # replays every captured non-None stage
```

### Multi-scenario sweep with `ForecastModelScenario`

`ForecastModelScenario` (`src/eruption_forecast/model/forecast_model_scenario.py`) is a packaged sibling of `ForecastModel` that wraps one `ForecastModel` instance and loops `train → predict → evaluate → explain` over N `Scenario` `TypedDict`s. `calculate()` runs once; the shared tremor frame is reused by every scenario.

```python
from eruption_forecast.model.forecast_model_scenario import (
    Scenario, ForecastModelScenario,
)

scenarios: list[Scenario] = [
    {
        "name": "Scenario 1",
        "description": "Train on 1 eruption, forecast 2+",
        "train_start_date": "2025-01-01", "train_end_date": "2025-03-31",
        "prediction_start_date": "2025-04-01", "prediction_end_date": "2025-08-22",
        "prediction_window_step": 10, "prediction_window_step_unit": "minutes",
    },
    # ... more scenarios (see forecast-scenario.py)
]

fms = ForecastModelScenario(
    station="OJN", channel="EHZ", network="VG", location="00",
    day_to_forecast=2, n_jobs=8,
    eruption_dates=["2025-03-20", "2025-04-10", "2025-04-22"],
    scenarios=scenarios,
)

(
    fms.calculate(start_date="2025-01-01", end_date="2025-12-31",
                  source="sds", sds_dir=r"D:\Data\OJN",
                  methods=["rsam", "dsar", "entropy"])
       .shared_training(window_step=6, window_step_unit="hours",
                        classifiers=["lite-rf", "rf"], seeds=25)
       .shared_prediction(use_features_from="files", plot_threshold=0.7)
       .shared_evaluation(model=["prediction", "training"], plot_aggregate=True)
       .shared_explanation(model=["prediction", "training"], max_display=20)
)
fms.run()   # loops the sweep, ships a Telegram document per scenario
```

`shared_evaluation` / `shared_explanation` take `model="prediction"`, `model="training"`, or a list of both. With a list, a single `run()` evaluates / explains every listed model per scenario, in order, writing each to its own `evaluation/{mode}/` / `explanation/{mode}/` directory.

`use_features_from="files"` extracts features once on scenario 1 and reuses the resulting matrix + labels CSV on scenarios 2..N — so **scenario 1's prediction window must span every datetime any later scenario predicts over**. Full walkthrough: [wiki/Pipeline-Walkthrough.md#forecastmodelscenario-workflow-forecast-scenariopy](wiki/Pipeline-Walkthrough.md#forecastmodelscenario-workflow-forecast-scenariopy).

### Persist stage outputs explicitly

```python
fm.TrainingModel.save()       # → {output_dir}/TrainingModel_{basename}.pkl
fm.PredictionModel.save()     # → {output_dir}/PredictionModel_{basename}.pkl
fm.EvaluationModel.save()     # → {output_dir}/EvaluationModel_{basename}.pkl
```

### Per-stage config snapshots

Each stage model also auto-saves its own YAML at the end of its main run
method — `tm.save_config()`, `pm.save_config()`, `em.save_config()`,
`xm.save_config()` all default to a stage-namespaced path under the station
dir:

```
{station_dir}/training/training.config.yaml         # auto at end of fit()
{station_dir}/prediction/prediction.config.yaml     # auto at end of forecast()
{station_dir}/evaluation/{kind}/evaluation.config.yaml  # auto at end of evaluate()
{station_dir}/explanation/{kind}/explanation.config.yaml # auto at end of explain()
{station_dir}/training/labels/label.config.yaml     # auto at end of LabelBuilder.build()
```

When `prefix_config` is set on `ForecastModel` (or any stage model), it is
slugified and inserted before `.config` — e.g. `prefix_config="Scenario 1"`
writes `training.scenario-1.config.yaml`. `ForecastModelScenario` sets it per
scenario automatically.

### Silence logging during batch jobs

```python
from eruption_forecast import disable_logging, enable_logging
from eruption_forecast.logger import set_log_level, set_log_directory

disable_logging()
fm.calculate(...).train(...).predict(...)       # silent
enable_logging()

set_log_level("WARNING")                        # console-only level
set_log_directory("logs/2026-06-10")            # move file handler
```

### Per-category error log files

Failures inside subsystems can be routed to their own dated log file instead of
being mixed into `logs/forecast_YYYY-MM-DD.log`. The default installation
registers a `telegram` category, so every warning emitted by
`TelegramNotification` (network errors, missing credentials, non-2xx responses)
lands in `logs/telegram_YYYY-MM-DD.log` and is excluded from the general and
error logs. Register a category *before* emitting under its name — unregistered
categories have no dedicated sink and fall back to the general log.

```python
from eruption_forecast.logger import get_category_logger, register_error_category

# Register a new category on the fly (level and retention are optional).
register_error_category("data_source", level="WARNING", retention="30 days")

# Emit records that get routed to logs/data_source_YYYY-MM-DD.log.
get_category_logger("data_source").warning("FDSN client timed out")
```

All file sinks rotate daily at 00:00 and compress rotated files to ZIP; writes
use `enqueue=True` so they are safe from `joblib` worker processes. Set
`DISABLE_LOGGING=1` before import to skip handler registration entirely —
child processes inherit the env var so silenced parents produce silent workers.

> Telegram + logging full reference: [wiki/Configuration.md](wiki/Configuration.md)

---

## Supported Classifiers

| Key | sklearn class | Imbalance handling | Notes |
|-----|---------------|---------------------|-------|
| `rf` | `RandomForestClassifier` | `class_weight="balanced"` | Default; robust baseline |
| `lite-rf` | `RandomForestClassifier` | `class_weight="balanced"` | Smaller grid for faster training |
| `gb` | `GradientBoostingClassifier` | natural | — |
| `xgb` | `XGBClassifier` | `scale_pos_weight` grid | — |
| `svm` | `SVC` | `class_weight="balanced"` | — |
| `lr` | `LogisticRegression` | `class_weight="balanced"` | Fast, interpretable |
| `nn` | `MLPClassifier` | none | — |
| `dt` | `DecisionTreeClassifier` | `class_weight="balanced"` | Interpretable baseline |
| `knn` | `KNeighborsClassifier` | none | — |
| `nb` | `GaussianNB` | none | Fast baseline |
| `voting` | `VotingClassifier` (RF + XGBoost soft vote) | combined | — |

`classifiers=` accepts `str` or `list[str]`. One `SeedEnsemble` is built per classifier and bundled into a single `ClassifierEnsemble` for consensus forecasting.

> Hyperparameter grids and tuning: [wiki/Training-Workflow.md](wiki/Training-Workflow.md)

## Cross-Validation Strategies

| `cv_strategy` | sklearn class | Best for |
|---------------|---------------|----------|
| `shuffle-stratified` (default) | `StratifiedShuffleSplit` | Random splits with stratification |
| `stratified` | `StratifiedKFold` | Strict k-fold with class-distribution preservation |
| `shuffle` | `ShuffleSplit` | Random splits without stratification |

`timeseries` (`TimeSeriesSplit`) is available via the lower-level `ClassifierModel` directly but is not exposed on `fm.train(...)`.

## Imbalance Handling

| `resample_method` | Behaviour |
|-------------------|-----------|
| `"auto"` (default) | Apply `"under"` (`RandomUnderSampler`) when the minority-class share is below `minority_threshold` (default `0.15`), otherwise skip |
| `"under"` | Always apply `RandomUnderSampler` |
| `"over"` | Always apply `RandomOverSampler` |
| `None` | Skip resampling entirely |

`sampling_strategy=0.75` (default) is the target ratio passed to the resampler.

---

## Output Directory Structure

All outputs land under `{output_dir}/{network}.{station}.{location}.{channel}/` (e.g., `output/VG.OJN.00.EHZ/`).

```
{station_dir}/
├── tremor/                                  # CalculateTremor
│   ├── daily/                               # per-day CSVs (removed when cleanup_daily_dir=True)
│   ├── figures/                             # daily plots (plot_daily=True)
│   └── tremor-interpolated_{nslc}_{start}-{end}.csv  # merged tremor CSV
│
├── training/                                # TrainingModel
│   ├── training.config.yaml                 # tm.save_config() — auto at end of fit()
│   ├── labels/                              # LabelBuilder: label_*.csv, label.config.yaml,
│   │                                        #   eruption_dates_*.csv, *_distribution.png
│   ├── tremor/tremor-matrix_*.csv           # TremorMatrixBuilder (+ per_method/)
│   ├── features/{cv-slug}/                  # tsfresh matrix (+ extracted/ per column), per-seed CSVs, top-N features
│   └── classifiers/
│       ├── ClassifierEnsemble_{CVName}.{pkl,json}   # e.g. ClassifierEnsemble_StratifiedShuffleSplit.pkl
│       └── {ClassifierName}/{cv-slug}/              # e.g. RandomForestClassifier/stratified-shuffle-split/
│           ├── models/{seed:05d}.pkl
│           ├── trained-model__{suffix}.json
│           └── SeedEnsemble_{suffix}.pkl
│
├── prediction/                              # PredictionModel
│   ├── prediction.config.yaml               # pm.save_config() — auto at end of forecast()
│   ├── tremor/tremor-matrix_*.csv           # forecast-grid tremor matrix (+ per_method/)
│   ├── features/                            # forecast-grid features (+ extracted/ per column)
│   ├── results/
│   │   ├── {ClassifierName}/{seed:05d}.csv  # per-seed probabilities (save_seed_result=True)
│   │   └── forecast-results_{basename}.csv  # consensus + per-classifier forecast table
│   └── figures/forecast_{basename}.{png,pdf}
│
├── evaluation/                              # EvaluationModel
│   ├── training/                            # when model="training"
│   └── prediction/                          # when model="prediction"
│       ├── evaluation.config.yaml                  # em.save_config() — auto at end of evaluate()
│       ├── classifiers/{ClfName}/
│       │   ├── predictions/{y_proba,y_pred}.csv   # (n_samples × n_seeds)
│       │   └── figures/
│       │       ├── aggregate/{plot_name}.{png,csv}
│       │       └── {plot_name}/{seed:05d}.png      # plot_per_seed=True
│       ├── labels/y_true.csv                       # prediction reuse only
│       └── comparison/                             # ClassifierComparator
│
├── explanation/                             # ExplanationModel
│   ├── training/                            # when upstream model.kind=="training"
│   └── prediction/                          # when upstream model.kind=="prediction"
│       ├── explanation.config.yaml                 # xm.save_config() — auto at end of explain()
│       ├── classifiers/{ClfName}/
│       │   ├── ClassifierExplanation_{ClfName}.pkl
│       │   ├── shap_values/{seed:05d}.pkl
│       │   └── figures/
│       │       ├── {bar,beeswarm}/{seed:05d}.png            # plot_per_seed=True
│       │       └── aggregate/{bar,beeswarm}.{png,csv}       # plot_aggregate=True
│       └── eruptions/{YYYY-MM-DD}/
│           └── {ClfName}_{datetime}_seed=_index=.png
│
│   # Cache pickles live next to each stage's other outputs —
│   # no separate cache/ subtree:
│   #   training/{hash}.TrainingModel.pkl + .params.json
│   #   prediction/{hash}.PredictionModel.pkl + .params.json
│   #   evaluation/{kind}/{hash}.EvaluationModel.pkl + .params.json
│   #   explanation/{kind}/{hash}.ExplanationModel.pkl + .params.json
│
├── forecast.config.yaml                     # fm.save_config()
└── {Training,Prediction,Evaluation}Model_*.pkl   # optional legacy save — .save() without identity
```

> Full tree with slug tables and filename conventions: [wiki/Output-Structure.md](wiki/Output-Structure.md)

---

## Requirements

### Core dependencies

- Python ≥ 3.11
- pandas ≥ 3.0.0, numpy, scipy
- obspy (seismic data processing)
- tsfresh ≥ 0.22, < 0.23 (time-series feature extraction). Upgrading from an older version? See [Upgrading tsfresh](wiki/Output-Structure.md#upgrading-tsfresh)
- scikit-learn, imbalanced-learn
- xgboost ≥ 3.x
- shap ≥ 0.46
- joblib
- matplotlib, seaborn
- loguru
- python-dotenv (Telegram credentials)

### Development dependencies

- [`ruff`](https://docs.astral.sh/ruff/) — linting + auto-fix
- [`ty`](https://github.com/astral-sh/ty) — type checking
- `pytest` + `pytest-cov` — testing and coverage

---

## Development

```bash
# Lint and auto-fix
uv run ruff check --fix src/

# Type check
uvx ty check src/

# Run tests (skip the ones that call the real Telegram API)
uv run pytest tests/ -m "not integration"

# Coverage report with missing lines
uv run pytest tests/ -m "not integration" --cov

# Circular-import check (run after any module move)
uv run pytest tests/test_imports.py -v

# Run the end-to-end pipeline
uv run python main.py
```

---

## Contributing

1. Fork the repository.
2. Create a feature branch from the latest target:
   - `fix/<name>` — bug fixes
   - `ft/<name>` — new features
   - `dev/<name>` — refactors, docs, tooling
3. Make changes with tests and updated wiki pages.
4. Pass linting + type checks: `uv run ruff check --fix src/ && uvx ty check src/`.
5. Run the circular-import test: `uv run pytest tests/test_imports.py -v`.
6. Submit a pull request against the configured base branch.

**Code style:** PEP 8, Google-style docstrings with explicit types, type hints on all public functions, no inline `import`s.

---

## Interactive labelling guide

The static [Pipeline Atlas](wiki/Architecture-Explorer.md#labelling-walkthrough) includes a **Labelling walkthrough** in its toolbar (`/labelling`). Step through Continuous labels, dynamic per-eruption labels and tremor-matrix construction using a two-day look-back, six-hour window step and three forecast calendar days including eruption day. Select timestamps to inspect labels and tremor slices, compare overlapping event histories, and simulate incomplete windows. All tremor values in this guide are synthetic; it does not run the Python pipeline.

## License

MIT License — see [LICENSE](LICENSE) for details.

**Disclaimer of Liability**: This software is provided "as is" without warranty of any kind, express or implied. The authors and contributors shall not be liable for any damages or losses arising from the use of this software. Volcanic eruption forecasting is inherently uncertain, and this software should be used only as a research tool, not for operational volcano monitoring or public safety decisions.

---

**Version:** 0.5.0
**Status:** Active Development
**Last Updated:** 2026-10-27
