from ml_fight.anomaly.oop.wrappers.pytorch_wrapper import PytorchWrapper
from ml_fight.anomaly.oop.wrappers.sklearn_wrapper import SklearnWrapper
from ml_fight.anomaly.oop.splitters import Splitter
from ml_fight.anomaly.oop.wrappers.model_wrapper import ModelWrapper
from ml_fight.anomaly.oop.wrappers.data import Data
from ml_fight.anomaly.oop.training.trainer import PytorchTrainer, SKlearnTrainer


class Experiment:
    def __init__(
        self,
        data: Data,
        splitter: Splitter,
        model_wrapper: ModelWrapper,
        logger=None,
        log_interval=None,
    ) -> None:

        self.data = data
        if isinstance(model_wrapper, SklearnWrapper):
            self.trainer = SKlearnTrainer(
                splitter=splitter,
                model_wrapper=model_wrapper,
                logger=logger,
                log_interval=log_interval,
            )
        elif isinstance(model_wrapper, PytorchWrapper):
            self.trainer = PytorchTrainer(
                splitter=splitter,
                model_wrapper=model_wrapper,
                logger=logger,
                log_interval=log_interval,
            )
        else:
            raise TypeError(
                f"Unsupported model_wrapper type {type(model_wrapper).__name__}: expected a SklearnWrapper or PytorchWrapper subclass."
            )

    def run(self):
        return self.trainer.run(self.data)
