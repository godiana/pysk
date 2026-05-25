from torch import nn, optim
import torchmetrics

from pysk.factories.base_factory import ModelWrapperFactory, instantiate_from_config, import_class
from pysk.wrappers.pytorch_wrapper import PytorchWrapper

class PytorchWrapperFactory(ModelWrapperFactory):
    """Factory that builds a ``PytorchWrapper`` from a config dict.

    Example:
        cfg = {
            "model": {
                "target": "pysk.models.nn_models.TinyModel",
                "params": {"input_dim": 1},
            },
            "optimizer": {
                "target": "torch.optim.Adam",
                "params": {"lr": 1e-3, "weight_decay": 1e-4},
            },
            "loss_fn": {
                "target": "torch.nn.CrossEntropyLoss",
                "params": {"reduction": "mean"},
            },
            "epochs": 2,
            "batch_size": 64,
            "device": "cpu",
            "metrics": [
                {"target": "torchmetrics.classification.Precision",
                 "params": {"task": "binary", "threshold": 0.3}},
                {"target": "torchmetrics.classification.Recall",
                 "params": {"task": "binary"}},
                {"target": "torchmetrics.classification.Accuracy",
                 "params": {"task": "binary"}},
            ],
        }

        wrapper = PytorchWrapperFactory().build(cfg)
    """

    def build_metrics(self, config: dict):
        metric_objs = super().build_metrics(config)
        return torchmetrics.MetricCollection(metric_objs)

    def build_optimizer(self, model: nn.Module, config: dict) -> optim.Optimizer:
        cfg = config["optimizer"]
        optimizer_cls = import_class(cfg["target"])
        params = cfg.get("params", {})
        return optimizer_cls(model.parameters(), **params)

    def build_loss_fn(self, config: dict):
        return instantiate_from_config(config["loss_fn"])

    def build(self, config: dict):
        model = self.build_model(config=config)
        loss_fn = self.build_loss_fn(config=config)
        optimizer = self.build_optimizer(model=model, config=config)
        metrics = self.build_metrics(config=config)
        device = config.get("device", "cpu")
        epochs = config["epochs"]
        batch_size = config["batch_size"]

        return PytorchWrapper(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            metrics=metrics,
        )