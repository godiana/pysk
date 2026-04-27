from ml_fight.anomaly.oop.factories.base_factory import BaseFactory, instantiate_from_config
from ml_fight.anomaly.oop.training.trainer import Trainer, SKlearnTrainer, PytorchTrainer
from ml_fight.anomaly.oop.factories.pytorch_wrapper_factory import PytorchWrapperFactory
from ml_fight.anomaly.oop.factories.sklearn_wrapper_factory import SklearnWrapperFactory


LIB_SPECS = {
    "sklearn": {"trainer": SKlearnTrainer, "wrapper_factory": SklearnWrapperFactory},
    "pytorch": {"trainer": PytorchTrainer, "wrapper_factory": PytorchWrapperFactory}
}


class TrainerFactory(BaseFactory):
    def build_splitter(self, config: dict):
        return instantiate_from_config(config["splitter"])

    def build_logger(self, config: dict):
        return instantiate_from_config(config["logger"])

    def build(self, config: dict) -> Trainer:
        # get info about lib's trainer and model wrapper
        lib = config["lib"]
        if lib not in LIB_SPECS:
            raise ValueError(f"Unknown lib {lib!r}. Expected one of {list(LIB_SPECS)}")
        lib_spec = LIB_SPECS[lib]

        # create model wrapper
        wrapper_factory = lib_spec["wrapper_factory"]()
        model_wrapper = wrapper_factory.build(config)

        # create splitter, logger, log_config
        splitter = self.build_splitter(config)
        logger = self.build_logger(config)
        log_config = config.get("log_config")

        # create trainer
        trainer_cls = lib_spec["trainer"]
        return trainer_cls(
            splitter=splitter,
            model_wrapper=model_wrapper,
            logger=logger,
            log_config=log_config,
        )

