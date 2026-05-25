# pysk

A small training framework that runs **PyTorch** and **scikit-learn** models
through a single, uniform pipeline: same trainer interface, same logger, same
data splitter, same metrics collection. Useful when you want to compare a deep
model and a classical baseline without writing two separate training loops.

## What's inside

- **Wrappers** (`pysk/wrappers/`) — thin adapters that expose the same
  `fit` / `evaluate` / `predict` / `to_dict` surface for PyTorch modules and
  for any sklearn-compatible estimator (including `imblearn` pipelines).
- **Trainers** (`pysk/training/`) — `PytorchTrainer` and `SKlearnTrainer`,
  both driven by a `Splitter` (e.g. `LOSOSplitter` for leave-one-subject-out
  cross-validation).
- **Factories** (`pysk/factories/`) — build a wrapper or a trainer from a
  plain config dict (`{"target": "package.Class", "params": {...}}`).
- **Metrics** (`pysk/metrics.py`) — torchmetrics on the PyTorch side,
  sklearn-style scorers wrapped behind the same `MetricsCollectionSK`
  interface on the sklearn side.
- **Logger** (`pysk/experiment_logger.py`) — `WandBLogger` by default;
  swap in your own `ExperimentLogger` subclass for any other backend.
- **Examples** (`pysk/examples/`) — three runnable scripts that exercise the
  whole stack end-to-end on synthetic data.

## Install

This project uses [Poetry](https://python-poetry.org/).

```bash
poetry install
```

Python 3.10+ is required.

## Configure W&B

The example scripts log to [Weights & Biases](https://wandb.ai/). Put your
API key in a `.env` file at the repo root:

```bash
WANDB_API_KEY=your-key-here
```

To run without uploading anything (useful for local smoke tests):

```bash
export WANDB_MODE=offline   # or WANDB_MODE=disabled to skip wandb entirely
```

## Run an example

Three example scripts live under `pysk/examples/`. Run them from the repo
root with poetry:

```bash
# scikit-learn pipeline (RandomForest + RandomOverSampler + StandardScaler)
# trained with LOSO cross-validation
poetry run python pysk/examples/test_run_sk.py

# same as above but built entirely from a config dict via the factory layer
poetry run python pysk/examples/test_run_sk_config.py

# tiny PyTorch binary classifier, also under LOSO
poetry run python pysk/examples/test_run_pytorch.py
```

Each example writes per-fold metrics to a JSON file in the working
directory (`*_training_results*.json`, gitignored) and syncs a run per fold
to W&B.

## Config-driven usage

The factory layer lets you describe a whole experiment as data:

```python
from pysk.training.experiment import Experiment

config = {
    "lib": "sklearn",
    "task": "classification",
    "experiment_name": "my_exp",
    "data":    {"target": "__main__.MyData"},
    "splitter":{"target": "pysk.splitters.LOSOSplitter"},
    "logger":  {"target": "pysk.experiment_logger.WandBLogger"},
    "model": {
        "target": "imblearn.pipeline.Pipeline",
        "steps": [
            {"name": "scaler", "target": "sklearn.preprocessing.StandardScaler"},
            {"name": "model",  "target": "sklearn.ensemble.RandomForestClassifier"},
        ],
    },
    "metrics": [
        {"target": "pysk.metrics.BinaryAccuracySK"},
        {"target": "pysk.metrics.BinaryF1SK"},
    ],
}

results = Experiment.from_config(config).run()
```

See `pysk/examples/test_run_sk_config.py` for a complete working example
and the docstrings on `PytorchWrapperFactory` / `SklearnWrapperFactory`
for the available config keys.
