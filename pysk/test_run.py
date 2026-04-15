import numpy as np
import json

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import RandomOverSampler
import imblearn.pipeline

import torch
from torch import optim
from torch import nn
from torch.utils.data import TensorDataset
from torchmetrics import MetricCollection
from torchmetrics.classification import Precision, Recall, F1Score, Accuracy, AUROC, ROC, PrecisionRecallCurve

from ml_fight.anomaly.oop.wrappers.data import ArrayData, TorchData
from ml_fight.anomaly.oop.wrappers.sklearn_wrapper import SklearnClassifierWrapper
from ml_fight.anomaly.oop.wrappers.pytorch_wrapper import PytorchBinaryClassifierWrapper

from ml_fight.anomaly.oop.models.nn_models import TinyBinaryClassifier
from ml_fight.anomaly.oop.metrics import SKMetricsCollection, BinaryClassificationMetric
from ml_fight.anomaly.oop.splitters import LOSOSplitter
from ml_fight.anomaly.oop.training.experiment import Experiment
from ml_fight.anomaly.oop.utils import get_device

# TODO check it !!!
def _json_default(o):
    if isinstance(o, torch.Tensor):
        t = o.detach().cpu()
        return float(t.item()) if t.numel() == 1 else t.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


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



#################################################################
# Sklearn training
#################################################################

data = ArrayData(X=X, y=y, subjects=subjects)

metrics = SKMetricsCollection([
    BinaryClassificationMetric(accuracy_score),
    BinaryClassificationMetric(precision_score),
    BinaryClassificationMetric(recall_score),
    BinaryClassificationMetric(f1_score),
    BinaryClassificationMetric(roc_auc_score),
])

pipe = imblearn.pipeline.Pipeline([
    ("scaler", StandardScaler()),
    ("sampler", RandomOverSampler()),
    ("model", RandomForestClassifier())
])

model_wrapper = SklearnClassifierWrapper(model=pipe, metrics=metrics)

exp = Experiment(data=data, splitter=splitter, model_wrapper=model_wrapper)
results = exp.run()

with open("sklearn_training_results.json", "w") as f:
    json.dump(results, f, indent=2)

# TODO average results



#################################################################
# Pytorch training
#################################################################

X_t = torch.as_tensor(X, dtype=torch.float32)
y_t = torch.as_tensor(y, dtype=torch.float32).unsqueeze(dim=1)

dataset = TensorDataset(X_t, y_t)
data = TorchData(dataset=dataset, subjects=subjects)

task="binary"
metrics = MetricCollection(
    {
        "Precision": Precision(task=task),
        "Recall": Recall(task=task), 
        "F1Score": F1Score(task=task), 
        "Accuracy": Accuracy(task=task), 
        "AUROC": AUROC(task=task)
    })

model = TinyBinaryClassifier(input_dim = X.shape[1])
model_wrapper = PytorchBinaryClassifierWrapper(
    model=model,
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9),
    loss_fn = nn.BCEWithLogitsLoss(),
    device = get_device(),
    metrics = metrics,
    epochs = 2,
    batch_size = 64,
)

exp = Experiment(data=data, splitter=splitter, model_wrapper=model_wrapper)
results = exp.run()

with open("torch_training_results.json", "w") as f:
    json.dump(results, f, indent=2, default=_json_default)

