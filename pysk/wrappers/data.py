import numpy as np

from abc import ABC, abstractmethod
from torch.utils.data import Subset


class Data(ABC):
    @abstractmethod
    def subset(self):
        pass


class ArrayData():
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def subset(self, indices):
        return ArrayData(self.X[indices], self.y[indices])


class TorchData():
    def __init__(self, dataset):
        self.dataset = dataset

    def subset(self, indices):
        return TorchData(Subset(self.dataset, indices))
