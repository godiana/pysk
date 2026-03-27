from model_wrapper import ModelWrapper
from ml_fight.anomaly.oop.wrappers import ModelWrapper


class SklearnWrapper(ModelWrapper):
    def __init__(self, model, metrics):
        super().__init__(model)
        self.metrics = metrics

    def fit(self, X, y):
        self.model.fit(X, y)
        return self # TODO check it

    def predict(self, X):
        return self.model.predict(X)
        

# TODO what if i want another threshold than 0.5 in evaluate method?


class SklearnClassifierWrapper(SklearnWrapper):
    def predict_proba(self, X):
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)
        else:
            return None

    def evaluate(self, X, y):
        y_prob = self.predict_proba(X)
        y_pred = self.predict(X)
        return self.metrics.compute(y_true=y, y_pred=y_pred, y_prob=y_prob)


class SkRegressorWrapper(SklearnWrapper):
    def evaluate(self, X, y):
        y_pred = self.predict(X)
        return self.metrics.compute(y_true=y, y_pred=y_pred, y_prob=None)