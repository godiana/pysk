from ml_fight.anomaly.oop.factories.base_factory import ModelWrapperFactory, instantiate_from_config, import_class
from ml_fight.anomaly.oop.metrics import MetricsCollectionSK
from ml_fight.anomaly.oop.wrappers.sklearn_wrapper import SklearnWrapper

# TODO example config


class SklearnWrapperFactory(ModelWrapperFactory):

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

    def build(self, config:dict):
        model = self.build_model(config=config)
        metrics = self.build_metrics(config=config)
        return SklearnWrapper(model=model, metrics=metrics)


#############################################################################
# RUN SKLEARN WRAPPER
##############################################################################

cfg = {
    "model": {
        "target": "imblearn.pipeline.Pipeline",
        "params": { "verbose": True },
        "steps": [
            {
                "name": "scaler",
                "target": "sklearn.preprocessing.StandardScaler"
            },
            {
                "name": "sampler",
                "target": "imblearn.over_sampling.RandomOverSampler",
                "params": { "random_state": 42 }
            },
            {
                "name": "model",
                "target": "sklearn.ensemble.RandomForestClassifier",
                "params": { "n_estimators": 200 }
            }
        ]
    },
    "metrics": [
        {"target": "ml_fight.anomaly.oop.metrics.BinaryPrecisionSK", "params": {"threshold": 0.3}},
        {"target": "ml_fight.anomaly.oop.metrics.BinaryRecallSK"},
    ],
}


####

f = SklearnWrapperFactory()
f.build_metrics(cfg)
f.build_model(cfg)
wrapper = f.build(cfg)
print(wrapper)