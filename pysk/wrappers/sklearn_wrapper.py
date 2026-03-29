from sklearn.base import BaseEstimator

from ml_fight.anomaly.oop.wrappers.data import ArrayData
from ml_fight.anomaly.oop.wrappers.model_wrapper import ModelWrapper
from ml_fight.anomaly.oop.metrics import SKMetricsCollection


class SklearnWrapper(ModelWrapper):
    def __init__(self, model: BaseEstimator, metrics: SKMetricsCollection):
        super().__init__(model)
        self.metrics = metrics
        self.epochs = 1
        self.train_results = None

    def predict(self, data: ArrayData):
        return self.model.predict(data.X)
    
    def evaluate(self, data: ArrayData):
        pass

    def fit(self, data: ArrayData):
        self.model.fit(data.X, data.y)
        self.train_results = self.evaluate(data)
        return self

# TODO what if i want another threshold than 0.5 in evaluate method?

class SklearnClassifierWrapper(SklearnWrapper):
    def predict_proba(self, data: ArrayData):
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(data.X)
        else:
            return None

    def evaluate(self, data: ArrayData):
        y_prob = self.predict_proba(data)
        y_pred = self.predict(data)
        return self.metrics.compute(y_true=data.y, y_pred=y_pred, y_prob=y_prob)


class SkRegressorWrapper(SklearnWrapper):
    def evaluate(self, data: ArrayData):
        y_pred = self.predict(data)
        return self.metrics.compute(y_true=data.y, y_pred=y_pred, y_prob=None)