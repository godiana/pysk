
from abc import abstractmethod
from logzero import logger

from torch.utils.data import DataLoader

from ml_fight.anomaly.oop.splitters import Splitter
from ml_fight.anomaly.oop.wrappers.data import ArrayData, Data, TorchData
from ml_fight.anomaly.oop.wrappers.model_wrapper import ModelWrapper


# TODO INIT FOR CHILD CLASSES TO DEFINE MODEL_WRAPPER TYPE

class Trainer:
    def __init__(self, splitter: Splitter, model_wrapper: ModelWrapper, logger=None, log_interval=None) -> None:
        self.splitter = splitter
        self.model_wrapper = model_wrapper
        self.logger = logger # TODO maybe not None as default
        self.log_interval = log_interval

    @abstractmethod
    def _train_eval_fold(self, train_data:Data, test_data:Data, fold: int):
        pass

    def run(self, data: Data):
        results = []
        for fold, (train_data, test_data) in enumerate(self.splitter.split(data)):
            fold_results = self._train_eval_fold(train_data, test_data, fold)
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
                    
                if self.log_interval and batch_idx % self.log_interval == 0: 
                    logger.info(f"loss: {batch_loss:>7f} [{self.model_wrapper.processed_samples}/{len(train_dataloader.dataset)}]")
                
            train_results = self.model_wrapper._epoch_results()
            test_results = self.model_wrapper.evaluate(test_dataloader)
                
            logger.info(f"fold {fold} epoch {epoch} avg loss train: {train_results.get('loss')}, test: {test_results.get('loss')}") 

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
            
        results.append({
                    "fold": fold,
                    "train": train_results,
                    "test": test_results
                    })
        return results
