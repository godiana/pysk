from torch import nn, optim
import torchmetrics

from ml_fight.anomaly.oop.factories.base_factory import ModelWrapperFactory, instantiate_from_config, import_class
from ml_fight.anomaly.oop.wrappers.pytorch_wrapper import PytorchWrapper


# TODO what about not existing keys in dict?

class PytorchWrapperFactory(ModelWrapperFactory):

    def build_metrics(self, config: dict):
        metric_objs = super().build_metrics(config)
        return torchmetrics.MetricCollection(metric_objs)

    def build_optimizer(self, model: nn.Module, config: dict) -> optim.Optimizer:
        cfg = config["optimizer"]
        optimizer_cls = import_class(cfg["target"])
        params = cfg.get("params", {})
        return optimizer_cls(model.parameters(), **params)

    def build_loss_fn(self, config: dict):
        cfg = config.get("loss_fn")
        return instantiate_from_config(cfg)

    def build(self, config: dict):
        model = self.build_model(config=config)
        loss_fn = self.build_loss_fn(config=config)
        optimizer = self.build_optimizer(model=model, config=config)
        metrics = self.build_metrics(config=config)
        device = config.get("device", "cpu")
        epochs = config.get("epochs", 1)
        batch_size = config.get("batch_size", 1)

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
# RUN PYTORCH WRAPPER
##############################################################################

cfg = {
    # TODO wrapper path
    #"wrapper": {"target": "pytorch_wrapper"},
    "wrapper": {"target": "ml_fight.anomaly.oop.wrappers.pytorch_wrapper.PytorchWrapper"},
    # TODO TinyModel path
    "model": {"target": "ml_fight.anomaly.oop.models.nn_models.TinyModel", "params": {"input_dim": 1}},
    "optimizer": {"target": "torch.optim.Adam", "params": {"lr": 1e-3, "weight_decay": 1e-4}},
    "epochs": 2,
    "batch_size": 64,
    "loss_fn": {"target": "torch.nn.CrossEntropyLoss", "params": {"reduction": "mean"}},
    "metrics": [
        {"target": "torchmetrics.classification.Precision", "params": {"task": "binary", "threshold": 0.3}},
        {"target": "torchmetrics.classification.Recall", "params": {"task": "binary"}},
        {"target": "torchmetrics.classification.Accuracy", "params": {"task": "binary"}},
    ],
}



from ml_fight.anomaly.oop.models.nn_models import TinyModel

f = PytorchWrapperFactory()

res = f.build_metrics(cfg)
res = f.build_optimizer(TinyModel(1),cfg)
res = f.build_loss_fn(cfg)
res = f.build_model(cfg)

res = f.build(cfg)
print(res)