from torch import nn, optim
from torchmetrics import MetricCollection
import torchmetrics.classification

from ml_fight.anomaly.oop.wrappers.pytorch_wrapper import PytorchWrapper


from ml_fight.anomaly.oop.metrics import SKMetricsCollection


# TODO delete later
from ml_fight.anomaly.oop.models.nn_models import TinyModel


OPTIMIZERS = {
  "SGD": optim.SGD,
  "Adam": optim.Adam,
}

LOSSES = {
    "CrossEntropyLoss": nn.CrossEntropyLoss
}

PYTORCH_MODELS = {
    "TinyModel": TinyModel
}

PYTORCH_METRICS = {
    "Precision": torchmetrics.classification.Precision,
    "Recall": torchmetrics.classification.Recall,
    "F1Score": torchmetrics.classification.F1Score,
    "Accuracy": torchmetrics.classification.Accuracy,
    "AUROC": torchmetrics.classification.AUROC,
    "ROC": torchmetrics.classification.ROC,
    "PrecisionRecallCurve": torchmetrics.classification.PrecisionRecallCurve,
}

SKLEARN_MODELS = {}
SKLEARN_METRICS = {}

class ModelWrapperFactory:
    def build_model(self, config: dict):
        cfg = config.get("model")
        lib = cfg.get("lib")
        name = cfg.get("name")
        params = cfg.get("params")
        if lib == "torch":
            model = PYTORCH_MODELS.get(name)
        elif lib == "sklearn":
            model = SKLEARN_MODELS.get(name)
        else:
            raise ValueError(f"Unsupported library {lib}. Expected 'torch' or 'sklearn'.")
        return model(**params)

class PytorchWrapperFactory(ModelWrapperFactory):

    def build_optimizer(self, model: nn.Module, config: dict) -> optim.Optimizer:
        cfg = config.get("optimizer")
        name = cfg.get("name")
        params = cfg.get("params")
        optimizer = OPTIMIZERS.get(name)
        return optimizer(model.parameters(), **params)

    def build_loss_fn(self, config: dict):
        cfg = config.get("loss_fn")
        name = cfg.get("name")
        params = cfg.get("params")
        loss_fn = LOSSES.get(name)
        return loss_fn(**params)


    # TODO move some code to parent class
    def build_metrics(self, config: dict):
        # torch metrics collection
        cfg = config.get("metrics", [])
        metric_objs = []
        for metric_cfg in cfg:
            name = metric_cfg.get("name") # TODO co jak by nie bylo name ?
            params = metric_cfg.get("params", {})
            metric = PYTORCH_METRICS.get(name)
            metric_obj = metric(**params)
            metric_objs.append(metric_obj)
        return MetricCollection(metric_objs)


    def build(self, config: dict):
        model = self.build_model(config=config)
        loss_fn = self.build_loss_fn(config=config)
        optimizer = self.build_optimizer(model=model, config=config)
        metrics = self.build_metrics(config=config)
        device = config.get("device", "cpu")
        epochs = config.get("epochs", 1)
        batch_size = config.get("batch_size")

        model_wrapper = PytorchWrapper(
            model = model,
            optimizer = optimizer,
            loss_fn = loss_fn,
            device = device,
            epochs = epochs,
            batch_size = batch_size,
            metrics = metrics)
        return model_wrapper


#############################################################################
# RUN
##############################################################################

cfg = {
    "model": {"lib": "torch", "name": "TinyModel", "params":{"input_dim":1}},
    "optimizer": {"name": "Adam", "params": {"lr": 1e-3, "weight_decay": 1e-4}},
    "epochs": 2,
    "batch_size" : 64,
    "loss_fn": {"name": "CrossEntropyLoss", "params": {"reduction": "mean"}},
    "metrics": [
        {"name": "Precision", "params": {"task":"binary" ,"threshold": 0.3}},
        {"name": "Recall", "params": {"task":"binary"}},
        {"name": "Accuracy", "params": {"task":"binary"}}
        ]
}



f = PytorchWrapperFactory()

res = f.build_metrics(cfg)
res = f.build_optimizer(TinyModel(1),cfg)
res = f.build_loss_fn(cfg)
res = f.build_model(cfg)

res = f.build(cfg)
print(res)