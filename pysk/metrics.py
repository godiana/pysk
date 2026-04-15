from abc import ABC, abstractmethod
from numpy.typing import ArrayLike
from typing import Callable


class BaseMetric(ABC):

    @abstractmethod
    def compute(self, y_true: ArrayLike, y_model: ArrayLike):
        pass


class SKMetric(BaseMetric):
    """Base class for scikitlearn metrics wrapper"""
    def __init__(self, metric_fn: Callable, **kwargs):
        self.metric_fn = metric_fn
        self.kwargs = kwargs
    
    def compute(self, y_true: ArrayLike, y_model: ArrayLike):
        return self.metric_fn(y_true, y_model, **self.kwargs)


class PredictionMetric(SKMetric):
    """Expects model.predict() output"""
    def compute(self, y_true: ArrayLike, y_pred: ArrayLike):
        return super().compute(y_true, y_pred)


class ClassificationMetric(SKMetric):
    """Expects model.predict_proba() output"""
    def compute(self, y_true: ArrayLike, y_prob: ArrayLike):
        predicted_classes = y_prob.argmax(axis=1)
        return super().compute(y_true, predicted_classes)


class BinaryClassificationMetric(SKMetric):
    """Expects model.predict_proba() output"""
    def __init__(self, metric_fn: Callable, threshold = 0.5, **kwargs):
        super().__init__(metric_fn, **kwargs)
        self.threshold = threshold

    def compute(self, y_true: ArrayLike, y_prob: ArrayLike):
        predicted_classes = (y_prob[:, 1] >= self.threshold).astype(int)
        return super().compute(y_true, predicted_classes)


class SKMetricsCollection():
    def __init__(self, metrics: list[SKMetric]):
        self.metrics = metrics
    
    def compute(self, y_true: ArrayLike, y_model: ArrayLike):
        """
        y_model should be 
        for classification: model.predict_proba() output
        for regression: model.predict() output
        """

        results = {}
        for metric in self.metrics:
            results[metric.metric_fn.__name__] = metric.compute(y_true, y_model)
        return results