from ml_fight.anomaly.oop.experiment_logger import ExperimentLogger
from ml_fight.anomaly.oop.factories.base_factory import instantiate_from_config
from ml_fight.anomaly.oop.factories.trainer_factory import TrainerFactory
from ml_fight.anomaly.oop.wrappers.pytorch_wrapper import PytorchWrapper
from ml_fight.anomaly.oop.wrappers.sklearn_wrapper import SklearnWrapper
from ml_fight.anomaly.oop.splitters import Splitter
from ml_fight.anomaly.oop.wrappers.model_wrapper import ModelWrapper
from ml_fight.anomaly.oop.wrappers.data import Data
from ml_fight.anomaly.oop.training.trainer import PytorchTrainer, SKlearnTrainer, Trainer
from ml_fight.anomaly.oop.log_config import LogConfig


# TODO use new configs for logging
# TODO ogarnij step w logowaniu :)
# TODO type annotation
# TODO change this lib name
# TODO logger using singleton patrern
# TODO co jak dojde do konca dataloaddera i chece go uzyc ponownie

class TrainingConfig:
    pass

class PytorchTrainingConfig:
    pass

class Experiment:
    def __init__(
        self,
        experiment_name: str,
        run_name: str | None,
        data: Data,
        trainer: Trainer
    ) -> None:
        self.experiment_name = experiment_name
        self.run_name = run_name
        self.data = data
        self.trainer = trainer

    @classmethod    
    def from_config(cls, config: dict):
        data = instantiate_from_config(config["data"])
        trainer = TrainerFactory().build(config)
        return cls(
            experiment_name=config["experiment_name"],
            run_name=config.get("run_name"),
            data=data,
            trainer=trainer)
        
    def run(self):
        return self.trainer.run(data = self.data, experiment_name=self.experiment_name, run_name=self.run_name)
