from abc import ABC, abstractmethod
from numpy.typing import ArrayLike
from typing import Callable
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve


class BaseMetric(ABC):

    @abstractmethod
    def compute(self, y_true: ArrayLike, y_model: ArrayLike):
        pass


class MetricSK(BaseMetric):
    """Base class for scikitlearn metrics wrapper"""
    def __init__(self, metric_fn: Callable, name: str | None = None, **kwargs):
        self.metric_fn = metric_fn
        self.name = name or metric_fn.__name__
        self.kwargs = kwargs
        
    def compute(self, y_true: ArrayLike, y_model: ArrayLike):
        return self.metric_fn(y_true, y_model, **self.kwargs)


class PredictionMetricSK(MetricSK):
    """Expects model.predict() output"""
    def compute(self, y_true: ArrayLike, y_pred: ArrayLike):
        return super().compute(y_true, y_pred)


class ClassificationMetricSK(MetricSK):
    """Expects model.predict_proba() output"""
    def compute(self, y_true: ArrayLike, y_prob: ArrayLike):
        predicted_classes = y_prob.argmax(axis=1)
        return super().compute(y_true, predicted_classes)


class BinaryClassificationMetricSK(MetricSK):
    """Expects model.predict_proba() output"""
    def __init__(self, metric_fn: Callable, threshold: float = 0.5, **kwargs):
        super().__init__(metric_fn, **kwargs)
        self.threshold = threshold

    def compute(self, y_true: ArrayLike, y_prob: ArrayLike):
        predicted_classes = (y_prob[:, 1] >= self.threshold).astype(int)
        return super().compute(y_true, predicted_classes)


class BinaryClassificationProbMetricSK(MetricSK):
    """Used for metrics that operate on probabilites. Expects model.predict_proba() output"""
    def __init__(self, metric_fn: Callable, **kwargs):
        super().__init__(metric_fn, **kwargs)

    def compute(self, y_true: ArrayLike, y_prob: ArrayLike):
        return super().compute(y_true, y_prob[:, 1])


#################################################################
# Metrics for use
#################################################################

class MetricsCollectionSK():
    def __init__(self, metrics: list[MetricSK]):
        self.metrics = metrics
    
    def compute(self, y_true: ArrayLike, y_model: ArrayLike):
        """
        y_model should be 
        for classification: model.predict_proba() output
        for regression: model.predict() output
        """

        results = {}
        for metric in self.metrics:
            results[metric.name] = metric.compute(y_true, y_model)
        return results


class BinaryAccuracySK(BinaryClassificationMetricSK):
    def __init__(self, **kwargs):
        super().__init__(metric_fn=accuracy_score, **kwargs)


class BinaryPrecisionSK(BinaryClassificationMetricSK):
    def __init__(self, **kwargs):
        super().__init__(metric_fn=precision_score, **kwargs)


class BinaryRecallSK(BinaryClassificationMetricSK):
    def __init__(self, **kwargs):
        super().__init__(metric_fn=recall_score, **kwargs)


class BinaryF1SK(BinaryClassificationMetricSK):
    def __init__(self, **kwargs):
        super().__init__(metric_fn=f1_score, **kwargs)


class BinaryRocAucSK(BinaryClassificationProbMetricSK):
    def __init__(self, **kwargs):
        super().__init__(metric_fn=roc_auc_score, **kwargs)


class RocCurveSK(BinaryClassificationProbMetricSK):
    def __init__(self, **kwargs):
        super().__init__(metric_fn=roc_curve, **kwargs)

