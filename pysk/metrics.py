from abc import ABC, abstractmethod

from sklearn.metrics import accuracy_score, classification_report, average_precision_score, roc_curve, roc_auc_score
from numpy.typing import ArrayLike
from typing import Callable


class Metric(ABC):
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    @abstractmethod
    def compute(self): # what to put as arg?
        pass


class SKMetric(Metric):
    def __init__(self, metric_fn: Callable, **kwargs):
        super().__init__(**kwargs) 
        self.metric_fn = metric_fn
    
    def compute(self, y_true: ArrayLike, y_pred_or_prob: ArrayLike):
        return self.metric_fn(y_true, y_pred_or_prob, **self.kwargs)


class SKPredMetric(SKMetric):
    def compute(self, y_true: ArrayLike, y_pred: ArrayLike):
        return super().compute(y_true, y_pred)


class SKBinaryProbMetric(SKMetric):
    def compute(self, y_true: ArrayLike, y_prob: ArrayLike):
        return super().compute(y_true, y_prob[:,1])


class SKMetricsCollection():
    def __init__(self, metrics: list[SKMetric]):
        self.metrics = metrics
    
    def compute(self, y_true: ArrayLike, y_pred: ArrayLike, y_prob: ArrayLike | None = None):
        results = {}
        for metric in self.metrics:
            if isinstance(metric, SKPredMetric):
                y_pred_or_prob = y_pred
            elif isinstance(metric, SKBinaryProbMetric):
                y_pred_or_prob = y_prob
            else:
                raise NotImplementedError( f"Metric {metric.__class__.__name__} is not supported in this collection.")
            results[metric.metric_fn.__name__] = metric.compute(y_true, y_pred_or_prob)
        return results


'''
class Metric(ABC):
    @abstractmethod
    def compute(self):
        pass

class PredMetric(Metric):
    def compute(self, y_true, y_pred):
        pass

class ProbMetric(Metric):
    def compute(self, y_true, y_prob):
        pass

class AccuracySK(PredMetric):
    def compute(self, y_true, y_pred):
        return accuracy_score(y_true, y_pred)

class ClassificationReportSK(PredMetric):
    def compute(self, y_true, y_pred):
        return classification_report(y_true, y_pred)
'''