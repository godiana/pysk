
from abc import ABC, abstractmethod
from torch.utils.data import DataLoader

from ml_fight.anomaly.oop.splitters import Splitter
from ml_fight.anomaly.oop.wrappers.data import ArrayData, Data, TorchData
from ml_fight.anomaly.oop.wrappers.model_wrapper import ModelWrapper
from ml_fight.anomaly.oop.log_config import LogConfig
from ml_fight.anomaly.oop.experiment_logger import ExperimentLogger

# TODO INIT FOR CHILD CLASSES TO DEFINE MODEL_WRAPPER TYPE


class IDictable:
    @abstractmethod
    def to_dict(self):
        pass

class Trainer(IDictable):
    def __init__(
        self,
        splitter: Splitter,
        model_wrapper: ModelWrapper,
        logger: ExperimentLogger,
        log_config: LogConfig | None = None
    ) -> None:
        self.splitter = splitter
        self.model_wrapper = model_wrapper
        self.logger = logger 
        self.log_config = log_config
      
    def to_dict(self):
        return {
            "trainer": self.__class__.__name__,
            "splitter": self.splitter.__class__.__name__,
            "model_wrapper": self.model_wrapper.to_dict(),
            "logger": self.logger.__class__.__name__,
            #"log_config"
        }
        
    @abstractmethod
    def _train_eval_fold(self, train_data:Data, test_data:Data, fold: int):
        pass

            
    # TODO case when i have only one fold
    def run(self, data: Data, experiment_name: str, run_name: str | None):
        results = []
        for fold, (train_data, test_data) in enumerate(self.splitter.split(data)):

            # TODO logging safely?
            self.logger.start_run(
                experiment_name=experiment_name,
                run_name=f"{run_name}/fold-{fold}",
                group=run_name,
                # TODO pass exp config ?
                config=self.to_dict(),  
            )
            fold_results = self._train_eval_fold(train_data, test_data, fold)

            self.logger.end_run()
            results.extend(fold_results)
        return results


class PytorchTrainer(Trainer):
    def _train_eval_fold(self, train_data:TorchData, test_data:TorchData, fold: int):
        results = []

        train_dataloader = DataLoader(train_data.dataset, batch_size = self.model_wrapper.batch_size, shuffle = True)
        test_dataloader = DataLoader(test_data.dataset, batch_size = self.model_wrapper.batch_size, shuffle = False)

        for epoch in range(self.model_wrapper.epochs):

            self.model_wrapper._before_epoch()
            for batch_idx, batch in enumerate(train_dataloader):
                batch_loss = self.model_wrapper._train_batch(batch)

                # TODO logging   - what about step?
                if self.log_config and self.log_config.log_interval and batch_idx % self.log_config.log_interval == 0: 
                    self.logger.log_metrics({"batch_loss":batch_loss})
                
            train_results = self.model_wrapper._epoch_results()
            test_results = self.model_wrapper.evaluate(test_dataloader)

            self.logger.log_metrics({"train": train_results, "test": test_results})

            results.append({
                "fold": fold,
                "epoch": epoch,
                "train": train_results,
                "test": test_results
                })
        return results


class SKlearnTrainer(Trainer):
    
    def _train_eval_fold(self, train_data:ArrayData, test_data:ArrayData, fold: int):
        results = []
        self.model_wrapper.fit(train_data)
        train_results = self.model_wrapper.evaluate(train_data)
        test_results = self.model_wrapper.evaluate(test_data)
        self.logger.log_metrics({"train": train_results, "test": test_results})
            
        results.append({
                    "fold": fold,
                    "train": train_results,
                    "test": test_results
                    })
        return results
