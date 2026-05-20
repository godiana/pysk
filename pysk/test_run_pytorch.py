from ml_fight.anomaly.oop.training.trainer import PytorchTrainer
import numpy as np
import json
from sklearn.datasets import make_classification
from datetime import datetime

import torch
from torch import optim
from torch import nn
from torch.utils.data import TensorDataset
from torchmetrics import MetricCollection
from torchmetrics.classification import Precision, Recall, F1Score, Accuracy, AUROC, ROC, PrecisionRecallCurve

from ml_fight.anomaly.oop.wrappers.data import TorchData
from ml_fight.anomaly.oop.wrappers.pytorch_wrapper import PytorchBinaryClassifierWrapper
from ml_fight.anomaly.oop.models.nn_models import TinyBinaryClassifier
from ml_fight.anomaly.oop.splitters import LOSOSplitter
from ml_fight.anomaly.oop.training.experiment import Experiment
from ml_fight.anomaly.oop.utils import get_device
from ml_fight.anomaly.oop.experiment_logger import WandBLogger
from ml_fight.anomaly.oop.log_config import NNLogConfig

from dotenv import load_dotenv
load_dotenv()

# TODO check it !!!
def _json_default(o):
    if isinstance(o, torch.Tensor):
        t = o.detach().cpu()
        return float(t.item()) if t.numel() == 1 else t.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


#################################################################
# Exp names
#################################################################

now = datetime.now().strftime("%Y%m%d-%H%M")
experiment_name=f"exp"
run_name=f"run_{now}"


#################################################################
# Data and splitter and logger
#################################################################

X, y = make_classification(
    n_classes=2,
    n_samples=5000,
    random_state=42,
)
subjects = np.random.randint(1, 11, size=5000)

splitter = LOSOSplitter()

logger = WandBLogger()
log_config = NNLogConfig(log_interval=1000)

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
    epochs = 3,
    batch_size = 64,
)

metrics = model_wrapper.fit(data)


trainer = PytorchTrainer(
    splitter=splitter,
    model_wrapper=model_wrapper,
    logger=logger,
    log_config=log_config
)

exp = Experiment(
    experiment_name=experiment_name,
    run_name=run_name,
    data=data,
    trainer=trainer)
results = exp.run()

with open("torch_training_results.json", "w") as f:
    json.dump(results, f, indent=2, default=_json_default)
