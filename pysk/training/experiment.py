from __future__ import annotations
import datetime

from ml_fight.anomaly.oop.factories.base_factory import instantiate_from_config
from ml_fight.anomaly.oop.factories.trainer_factory import TrainerFactory
from ml_fight.anomaly.oop.wrappers.data import Data
from ml_fight.anomaly.oop.training.trainer import Trainer

class Experiment:
    def __init__(
        self,
        experiment_name: str,
        run_name: str | None,
        data: Data,
        trainer: Trainer
    ) -> None:
        self.experiment_name = experiment_name
        self.run_name = run_name or f"run_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}"
        self.data = data
        self.trainer = trainer
   

    @classmethod    
    def from_config(cls, config: dict) -> Experiment:
        data = instantiate_from_config(config["data"])
        trainer = TrainerFactory().build(config)
        return cls(
            experiment_name=config["experiment_name"],
            run_name=config.get("run_name"),
            data=data,
            trainer=trainer)
        
    def run(self):
        return self.trainer.run(data = self.data, experiment_name=self.experiment_name, run_name=self.run_name)
