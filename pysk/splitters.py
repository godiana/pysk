from abc import ABC, abstractmethod
import numpy as np
from typing import Iterator
from ml_fight.anomaly.oop.wrappers.data import Data


class Splitter(ABC):

    @abstractmethod
    def split(self, data: Data) -> Iterator[tuple[Data, Data]]:
        pass
   


class LOSOSplitter(Splitter):

    def split(self, data: Data) -> Iterator[tuple[Data, Data]]:
        # data should be dataloader or tuple (X,y)
        # subjects should be np array of subjects corresponding to each index in data [1,1,1,1,2,2,3,3,3,3,3]

        for subject in np.unique(data.subjects):
            train_idx = np.where(data.subjects != subject)[0]
            test_idx = np.where(data.subjects == subject)[0]

            train_data = data.subset(train_idx)
            test_data = data.subset(test_idx)

            yield (train_data, test_data)