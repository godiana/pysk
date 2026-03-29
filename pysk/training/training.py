from typing import Any


from ml_fight.anomaly.oop.splitters import Splitter
from ml_fight.anomaly.oop.wrappers.data import Data
from ml_fight.anomaly.oop.wrappers.model_wrapper import ModelWrapper


class Training():
    def __init__(self, splitter: Splitter, model_wrapper: ModelWrapper) -> None:
        self.splitter = splitter
        self.model_wrapper = model_wrapper


    def run(self, data: Data):
        all_results = []
        for fold, (train_data, test_data) in enumerate(self.splitter.split(data)):

            for epoch in range(self.model_wrapper.epochs):
                self.model_wrapper.fit(train_data)
                train_results = self.model_wrapper.train_results
                test_results = self.model_wrapper.evaluate(test_data)
                all_results.append({
                    "fold": fold,
                    "epoch": epoch,
                    "train": train_results,
                    "test": test_results
                    })
        return all_results
