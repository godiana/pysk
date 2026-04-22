from abc import ABC, abstractmethod
import wandb

class ExperimentLogger(ABC):

    @abstractmethod
    def start_run(
        self,
        experiment_name: str | None = None,
        run_name: str | None = None,
        run_id: str | None = None,
        config: dict | None = None,
        **kwargs
    ):
        pass
    
    @abstractmethod
    def end_run(self):
        pass
    
    @abstractmethod
    def log_metrics(self, metrics:dict, step: int | None = None):
        pass


class WandBLogger(ExperimentLogger):

    """Weights and Biases Logger"""

    def start_run(
        self,
        experiment_name: str | None,
        run_name: str | None = None,
        run_id: str | None = None,
        config: dict | None = None,
        **kwargs
        ):
        return wandb.init(
            project = experiment_name,
            name = run_name,
            id = run_id,
            config = config,
            **kwargs
        )

    def end_run(self):
            wandb.finish()

    def log_metrics(self, metrics: dict, step: int | None = None):
        wandb.log(metrics, step=step)

        

