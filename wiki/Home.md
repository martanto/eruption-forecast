# eruption-forecast Wiki

Explore the interactive [Training walkthroughs](Training-Walkthroughs.md): Features Matrix, Random Under Sampler, Seed Ensemble, Feature Selection, Grid CV and Classifier Ensemble, following the Atlas Labelling page and ahead of its Prediction walkthrough.

A Python package for volcanic eruption forecasting from continuous seismic tremor and machine-learning ensembles.

---

## ⚠️ Research Use Only

`eruption-forecast` produces **probabilistic** eruption likelihoods, not deterministic warnings. 
It is a research tool and must not be used as the sole basis for public safety decisions. Always consult qualified volcanologists and official observatory bulletins.

---

## Navigation

[Pipeline Atlas: interactive architecture explorer](Architecture-Explorer) offers Pipeline and Timeline views, source excerpts, scenario comparisons and implementation caveats. Run it locally from `app/`; it does not execute Python models. To reuse its forecast probability and ROC charts in another app, see [Reusing the Forecast Charts](Forecast-Chart-Reuse).

| # | Page | Description |
|---|------|-------------|
| 1 | [Getting Started](Getting-Started) | Prerequisites, installation, dev commands |
| 2 | [Data Sources](Data-Sources) | SDS archive layout, FDSN web service, local caching |
| 3 | [Usage](Usage) | Quick Start + annotated end-to-end example |
| 4 | [Pipeline Walkthrough](Pipeline-Walkthrough) | Research Workflow (`main.py`) + Scenarios Workflow (`forecast-scenario.py`) |
| 5a | [Training Workflow](Training-Workflow) | `TrainingModel`, classifiers, CV, imbalance, parallelism |
| 5b | [Prediction Workflow](Prediction-Workflow) | `PredictionModel`, forecast outputs, consensus |
| 5c | [Evaluation Workflow](Evaluation-Workflow) | `EvaluationModel`, `MetricsEnsemble`, `ClassifierComparator` |
| 5d | [Explanation Workflow](Explanation-Workflow) | `ExplanationModel`, `ExplainerEnsemble`, per-seed SHAP |
| 6 | [Visualization](Visualization) | Plot catalog + output paths |
| 7 | [Configuration](Configuration) | `ForecastConfig`, YAML save/replay, Telegram, logging |
| 8 | [Output Structure](Output-Structure) | Full directory tree + slug conventions |
| 9 | [Architecture](Architecture) | Package layout, class relationships, data flow |
| 10 | [API Reference](API-Reference) | Constructor + method parameter tables |
| ⚠️ | [Feature Count Sweep](Feature-Count-Sweep) | **Experimental** — post-hoc `top_n_features` recommender (`ft/feature-count-sweep`) |

---

## What This Package Does

```
                Raw Seismic (SDS / FDSN)
                        │
                        ▼
            ┌───────────────────────┐
            │   CalculateTremor     │  RSAM + DSAR + Shannon Entropy
            └──────────┬────────────┘  per frequency band
                       │
                       ▼
            ┌───────────────────────┐
            │     TrainingModel     │  LabelBuilder → FeaturesBuilder → fit
            │  (BaseModel)          │  multi-seed GridSearchCV
            │                       │  produces ClassifierEnsemble
            └──────────┬────────────┘
                       │  ClassifierEnsemble  (N classifiers × M seeds)
                       │
              ┌────────┴────────┐
              ▼                 ▼
   ┌───────────────────┐  ┌──────────────────────┐
   │  PredictionModel  │  │   EvaluationModel    │  (n_samples × n_seeds)
   │  forecast grid →  │  │  MetricsEnsemble +   │  y_proba / y_pred CSVs
   │  probabilities    │  │  ClassifierComparator│  aggregate plots
   └─────────┬─────────┘  └──────────┬───────────┘
             │                       │
             └───────────┬───────────┘
                         ▼
            ┌───────────────────────────┐
            │     ExplanationModel      │  per-classifier SHAP
            │  ExplainerEnsemble →      │  TreeExplainer-only
            │  per-seed bar/beeswarm +  │  (rf, lite-rf, gb, xgb)
            │  per-eruption waterfall   │
            └───────────────────────────┘
```

The high-level `ForecastModel` class chains every stage with a fluent API:

```python
from eruption_forecast import ForecastModel

(
    ForecastModel(station="OJN", channel="EHZ", network="VG", location="00",
                  day_to_forecast=2, n_jobs=4)
    .calculate(start_date="2025-01-01", end_date="2025-12-31",
               source="sds", sds_dir="/data/sds")
    .train(start_date="2025-01-01", end_date="2025-07-26",
           eruption_dates=["2025-03-20", "2025-04-22", "..."],
           window_step=6, window_step_unit="hours",
           classifiers=["rf", "xgb"], seeds=25)
    .predict(start_date="2025-07-27", end_date="2025-08-22",
             window_step=10, window_step_unit="minutes",
             plot_threshold=0.7)
    .evaluate(model="prediction")
    .explain(model="prediction", plot_per_seed=True)
)
```

---

## Repository Map

```
eruption-forecast/
├── src/eruption_forecast/      Package source (78 .py files)
├── wiki/                       This wiki (Markdown sources)
├── tests/                      Unit tests
├── main.py                     Research Workflow - single train + predict
├── forecast-scenario.py        Scenarios Workflow - packaged multi-scenario orchestrator (ForecastModelScenario)
└── config.example.yaml         Annotated ForecastConfig template
```

---

## Key Links

- [README](https://github.com/martanto/eruption-forecast/blob/master/README.md)
- [`main.py` - Research Workflow](https://github.com/martanto/eruption-forecast/blob/master/main.py)
- [`forecast-scenario.py` - Scenarios Workflow](https://github.com/martanto/eruption-forecast/blob/master/forecast-scenario.py)
- [`config.example.yaml` - config template](https://github.com/martanto/eruption-forecast/blob/master/config.example.yaml)
