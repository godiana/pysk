# cd oop
# poetry run python test_run_sk.py


from ml_fight.anomaly.oop.training.trainer import SKlearnTrainer
import numpy as np
import json
from datetime import datetime

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import RandomOverSampler
import imblearn.pipeline

from ml_fight.anomaly.oop.wrappers.data import ArrayData
from ml_fight.anomaly.oop.wrappers.sklearn_wrapper import SklearnClassifierWrapper
from ml_fight.anomaly.oop.metrics import MetricsCollectionSK, BinaryClassificationMetricSK
from ml_fight.anomaly.oop.splitters import LOSOSplitter
from ml_fight.anomaly.oop.training.experiment import Experiment
from ml_fight.anomaly.oop.experiment_logger import WandBLogger

from dotenv import load_dotenv
load_dotenv()

#################################################################
# Data and splitter
#################################################################

X, y = make_classification(
    n_classes=2,
    n_samples=5000,
    random_state=42,
)
subjects = np.random.randint(1, 11, size=5000)

splitter = LOSOSplitter()

logger = WandBLogger()



#################################################################
# Sklearn training
#################################################################
now = datetime.now().strftime("%Y%m%d-%H%M")
experiment_name=f"exp_sk_pipeline"
run_name=f"run_{now}"

data = ArrayData(X=X, y=y, subjects=subjects)

metrics = MetricsCollectionSK([
    BinaryClassificationMetricSK(accuracy_score),
    BinaryClassificationMetricSK(precision_score),
    BinaryClassificationMetricSK(recall_score),
    BinaryClassificationMetricSK(f1_score),
    BinaryClassificationMetricSK(roc_auc_score),
])

pipe = imblearn.pipeline.Pipeline([
    ("scaler", StandardScaler()),
    ("sampler", RandomOverSampler()),
    ("model", RandomForestClassifier())
])

model_wrapper = SklearnClassifierWrapper(model=pipe, metrics=metrics)

trainer = SKlearnTrainer(
    splitter=splitter,
    model_wrapper=model_wrapper,
    logger=logger,
)

exp = Experiment(
    experiment_name=experiment_name,
    run_name=run_name,
    data=data,
    trainer=trainer
 )
        
results = exp.run()

with open("sklearn_training_results.json", "w") as f:
    json.dump(results, f, indent=2)


