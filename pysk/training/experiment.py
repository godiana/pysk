from ml_fight.anomaly.oop.experiment_logger import ExperimentLogger
from ml_fight.anomaly.oop.wrappers.pytorch_wrapper import PytorchWrapper
from ml_fight.anomaly.oop.wrappers.sklearn_wrapper import SklearnWrapper
from ml_fight.anomaly.oop.splitters import Splitter
from ml_fight.anomaly.oop.wrappers.model_wrapper import ModelWrapper
from ml_fight.anomaly.oop.wrappers.data import Data
from ml_fight.anomaly.oop.training.trainer import PytorchTrainer, SKlearnTrainer
from ml_fight.anomaly.oop.log_config import LogConfig


# TODO finish factory, make splitter, model wrapper using factory
# TODO use new configs for logging
# TODO ogarnij step w logowaniu :)
# TODO type annotation
# TODO change this lib name



class Experiment:
    def __init__(
        self,
        experiment_name: str,
        run_name: str | None,
        data: Data,
        splitter: Splitter,
        model_wrapper: ModelWrapper,
        logger: ExperimentLogger | None = None,
        log_config: LogConfig | None = None,
    ) -> None:
        self.experiment_name = experiment_name
        self.run_name = run_name
        self.data = data
        if isinstance(model_wrapper, SklearnWrapper):
            self.trainer = SKlearnTrainer(
                splitter=splitter,
                model_wrapper=model_wrapper,
                logger=logger,
                log_config=log_config,
            )
        elif isinstance(model_wrapper, PytorchWrapper):
            self.trainer = PytorchTrainer(
                splitter=splitter,
                model_wrapper=model_wrapper,
                logger=logger,
                log_config=log_config,
            )
        else:
            raise TypeError(
                f"Unsupported model_wrapper type {type(model_wrapper).__name__}: expected a SklearnWrapper or PytorchWrapper subclass."
            )

    def run(self):
        return self.trainer.run(data = self.data, experiment_name=self.experiment_name, run_name=self.run_name)
