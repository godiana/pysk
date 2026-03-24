class TrainingConfigs:
    def __init__(
        self,
        epochs: int,
        loss_fn,
        device,
        metrics,
        log_interval: int
    ):
        self.epochs = epochs
        self.loss_fn = loss_fn
        self.device = device
        self.metrics = metrics
        self.log_interval = log_interval