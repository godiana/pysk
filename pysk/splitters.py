from abc import ABC, abstractmethod
import numpy as np

from ml_fight.anomaly.oop.wrappers.data import Data


# TODO to jednak potrzebuje dataset na wejsciu do PytorchWrapper? 
# TODO type annotations porządne 


class Splitter(ABC):

    @abstractmethod
    def split(self):
        pass


class LOSOSplitter(Splitter):

    def split(self, data: Data, subjects):
        # data should be dataloader or tuple (X,y)
        # subjects should be np array of subjects corresponding to each index in data [1,1,1,1,2,2,3,3,3,3,3]

        for subject in np.unique(subjects):
            train_idx = np.where(subjects != subject)[0]
            test_idx = np.where(subjects == subject)[0]

            train_data = data.subset(train_idx)
            test_data = data.subset(test_idx)
            yield (train_data, test_data)


'''
# TODO pewnie usunąc IFy :p
class LOSOSplitter(Splitter):

    def split(self, data: Dataset | tuple, subjects):
        # data should be dataloader or tuple (X,y)
        # subjects should be np array of subjects corresponding to each index in data [1,1,1,1,2,2,3,3,3,3,3]

        for subject in np.unique(subjects):
            train_indices = np.where(subjects != subject)[0]
            test_indices = np.where(subjects == subject)[0]

            if isinstance(data, Dataset):
                train_dataset = Subset(data, train_indices)
                test_dataset = Subset(data, test_indices)
                yield (train_dataset, test_dataset)
            else:
                X, y = data
                X_train, y_train = X[train_indices], y[train_indices]
                X_test, y_test = X[test_indices], y[test_indices]
                yield ((X_train, y_train),(X_test, y_test))
'''