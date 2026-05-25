from pysk.factories.base_factory import ModelWrapperFactory, instantiate_from_config, import_class
from pysk.metrics import MetricsCollectionSK
from pysk.wrappers.sklearn_wrapper import SklearnClassifierWrapper, SkRegressorWrapper


SKLEARN_WRAPPERS = {
    "classification": SklearnClassifierWrapper,
    "regression": SkRegressorWrapper,
}


class SklearnWrapperFactory(ModelWrapperFactory):
    """Factory that builds an sklearn-compatible wrapper from a config dict.

    The ``task`` key selects which wrapper class to instantiate (see
    :data:`SKLEARN_WRAPPERS`). The ``model`` block may either point at a
    plain estimator or describe a pipeline via a ``steps`` list.

    Example:
        cfg = {
            "lib": "sklearn",
            "task": "classification",
            "model": {
                "target": "imblearn.pipeline.Pipeline",
                "params": {"verbose": True},
                "steps": [
                    {"name": "scaler",
                     "target": "sklearn.preprocessing.StandardScaler"},
                    {"name": "sampler",
                     "target": "imblearn.over_sampling.RandomOverSampler",
                     "params": {"random_state": 42}},
                    {"name": "model",
                     "target": "sklearn.ensemble.RandomForestClassifier",
                     "params": {"n_estimators": 200}},
                ],
            },
            "metrics": [
                {"target": "pysk.metrics.BinaryPrecisionSK",
                 "params": {"threshold": 0.3}},
                {"target": "pysk.metrics.BinaryRecallSK"},
            ],
        }

        wrapper = SklearnWrapperFactory().build(cfg)
    """

    def build_model(self, config: dict):
        model_cfg = config["model"]

        # build pipeline if steps exist
        steps_cfg = model_cfg.get("steps")
        if steps_cfg:
            steps = []
            for step_cfg in steps_cfg:
                name = step_cfg["name"]
                step_obj = instantiate_from_config(step_cfg)
                steps.append((name, step_obj))
            pipe_cls = import_class(model_cfg["target"])
            return pipe_cls(steps = steps, **model_cfg.get("params", {}))
        
        # build plain model otherwise
        else:
            return instantiate_from_config(model_cfg)

    def build_metrics(self, config: dict):
        metric_objs = super().build_metrics(config)
        return MetricsCollectionSK(metric_objs)

    def build(self, config: dict):
        model = self.build_model(config=config)
        metrics = self.build_metrics(config=config)

        task = config["task"]
        if task not in SKLEARN_WRAPPERS:
            raise ValueError(
                f"Unknown task {task!r}, expected one of {sorted(SKLEARN_WRAPPERS)}"
            )
        wrapper_cls = SKLEARN_WRAPPERS[task]
        return wrapper_cls(model=model, metrics=metrics)