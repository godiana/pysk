import numpy as np

from abc import ABC, abstractmethod
from torch.utils.data import Subset


class Data(ABC):
    @abstractmethod
    def subset(self):
        pass


class ArrayData(Data):
    def __init__(self, X, y, subjects = None):
        self.X = X
        self.y = y
        self.subjects = subjects

    def subset(self, indices):
        subj = None if self.subjects is None else self.subjects[indices]
        return ArrayData(self.X[indices], self.y[indices], subj)


class TorchData(Data):
    def __init__(self, dataset, subjects = None):
        self.dataset = dataset
        self.subjects = subjects

    def subset(self, indices):
        return TorchData(Subset(self.dataset, indices), self.subjects)
