
class TrainingConfig:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name


class PytorchTrainingConfig:
    def __init__(
        self,
        optimizer_name: str,
        lr: float,
        device: str,
        epochs: int,
        batch_size: int,
        loss_fn_name: str,
    ):
        self.optimizer_name = optimizer_name
        self.lr = lr
        self.device = device
        self.epochs = epochs
        self.batch_size = batch_size
        self.loss_fn_name = loss_fn_name


