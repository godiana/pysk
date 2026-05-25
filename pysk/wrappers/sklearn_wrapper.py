from sklearn.base import BaseEstimator

from ml_fight.anomaly.oop.wrappers.data import ArrayData
from ml_fight.anomaly.oop.wrappers.model_wrapper import ModelWrapper
from ml_fight.anomaly.oop.metrics import MetricsCollectionSK


class SklearnWrapper(ModelWrapper):
    def __init__(self, model: BaseEstimator, metrics: MetricsCollectionSK):
        super().__init__(model)
        self.metrics = metrics
        self.epochs = 1

        # TODO this is only for logger testing purposes, change it , add model hyperparameters
        '''
        self.config = {
            "model": self.model.__class__.__name__,
            }
        '''

    def to_dict(self) -> dict:
        return {
            "model": repr(self.model)
        }

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"model={repr(self.model)}, "
            f"epochs={self.epochs}"
            f")"
        )

    def __str__(self) -> str:
        return self.__repr__()

    def predict(self, data: ArrayData):
        return self.model.predict(data.X)
    
    def evaluate(self, data: ArrayData):
        pass

    def fit(self, data: ArrayData):
        self.model.fit(data.X, data.y)
        return self


class SklearnClassifierWrapper(SklearnWrapper):
    def predict_proba(self, data: ArrayData):
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(data.X)
        else:
            return None

    def evaluate(self, data: ArrayData):
        y_prob = self.predict_proba(data)
        return self.metrics.compute(y_true=data.y, y_model=y_prob)


class SkRegressorWrapper(SklearnWrapper):
    def evaluate(self, data: ArrayData):
        y_pred = self.predict(data)
        return self.metrics.compute(y_true=data.y, y_model=y_pred)