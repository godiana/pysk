import json
from datetime import datetime

import numpy as np
from dotenv import load_dotenv
from sklearn.datasets import make_classification

from ml_fight.anomaly.oop.training.experiment import Experiment
from ml_fight.anomaly.oop.wrappers.data import ArrayData


load_dotenv()


#################################################################
# Data class
#################################################################

class SyntheticClassificationData(ArrayData):
    def __init__(
        self,
        n_samples: int = 5000,
        n_classes: int = 2,
        n_subjects: int = 10,
        random_state: int = 42,
    ):
        X, y = make_classification(
            n_classes=n_classes,
            n_samples=n_samples,
            random_state=random_state,
        )
        rng = np.random.default_rng(random_state)
        subjects = rng.integers(1, n_subjects + 1, size=n_samples)
        super().__init__(X=X, y=y, subjects=subjects)


#################################################################
# Sklearn training from config
#################################################################

now = datetime.now().strftime("%Y%m%d-%H%M")

config = {
    "lib": "sklearn",
    "task": "classification",
    "experiment_name": "exp_sk_pipeline_config",
    "run_name": f"run_{now}",
    "data": {
        "target": "__main__.SyntheticClassificationData",
        "params": {
            "n_samples": 5000,
            "n_classes": 2,
            "n_subjects": 10,
            "random_state": 42,
        },
    },
    "splitter": {
        "target": "ml_fight.anomaly.oop.splitters.LOSOSplitter",
    },
    "logger": {
        "target": "ml_fight.anomaly.oop.experiment_logger.WandBLogger",
    },
    "model": {
        "target": "imblearn.pipeline.Pipeline",
        "steps": [
            {
                "name": "scaler",
                "target": "sklearn.preprocessing.StandardScaler",
            },
            {
                "name": "sampler",
                "target": "imblearn.over_sampling.RandomOverSampler",
            },
            {
                "name": "model",
                "target": "sklearn.ensemble.RandomForestClassifier",
            },
        ],
    },
    "metrics": [
        {"target": "ml_fight.anomaly.oop.metrics.BinaryAccuracySK"},
        {"target": "ml_fight.anomaly.oop.metrics.BinaryPrecisionSK"},
        {"target": "ml_fight.anomaly.oop.metrics.BinaryRecallSK"},
        {"target": "ml_fight.anomaly.oop.metrics.BinaryF1SK"},
        {"target": "ml_fight.anomaly.oop.metrics.BinaryRocAucSK"},
    ],
}

exp = Experiment.from_config(config)
results = exp.run()

with open("sklearn_training_results_config.json", "w") as f:
    json.dump(results, f, indent=2)
