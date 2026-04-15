from torchmetrics import MetricCollection

from ml_fight.anomaly.oop.splitters import Splitter
from ml_fight.anomaly.oop.wrappers.model_wrapper import ModelWrapper
from ml_fight.anomaly.oop.wrappers.data import Data
from ml_fight.anomaly.oop.metrics import SKMetricsCollection
from ml_fight.anomaly.oop.training.trainer import Trainer


class Experiment():
    def __init__(self, data: Data, splitter: Splitter, model_wrapper: ModelWrapper) -> None:
        self.data = data
        self.trainer = Trainer(splitter=splitter, model_wrapper=model_wrapper)

    def run(self):
        self.trainer.run(self.data)