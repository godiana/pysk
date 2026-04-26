from abc import abstractmethod, ABC
import importlib


def import_class(target: str):
    module_path, class_name = target.rsplit(".", 1)
    try:
        module = importlib.import_module(module_path)
        return getattr(module, class_name)
    except (ImportError, AttributeError) as e:
        raise RuntimeError(f"Could not import {target}: {e}")


def instantiate_from_config(config: dict):
    if "target" not in config:
        raise KeyError("Expected 'target' key in config.")
    cls = import_class(config["target"])
    return cls(**config.get("params", {}))


class ModelWrapperFactory(ABC):
    def build_model(self, config: dict):
        cfg = config.get("model")
        return instantiate_from_config(cfg)

    def build_metrics(self, config: dict):
        # torch metrics collection
        cfg = config.get("metrics", [])
        metric_objs = []
        for metric_cfg in cfg:
            metric_obj = instantiate_from_config(metric_cfg)
            metric_objs.append(metric_obj)
        return metric_objs
    
    @abstractmethod
    def build(self, config: dict):
        pass