
class LogConfig:
    def __init__(
        self,
        log_model: bool = False,
    ):
        # TODO logging model does not exist yet 
        self.log_model = log_model


class NNLogConfig(LogConfig):
    def __init__(
        self,
        log_model: bool = False,
        log_interval: int | None = None,
        watch_interval: int | None = None

    ):
        super().__init__(
            log_model=log_model)
        self.log_interval=log_interval
        # TODO maybe in future add checkpoint_interval, gradients watching 


        