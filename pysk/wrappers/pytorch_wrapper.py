import torch
from logzero import logger
from torch.utils.data import DataLoader

from ml_fight.anomaly.oop.wrappers.data import TorchData
from ml_fight.anomaly.oop.wrappers.model_wrapper import ModelWrapper


class PytorchWrapper(ModelWrapper):

    # TODO do i want to create it from config ?
    def __init__(self, model, optimizer, loss_fn, device, metrics, epochs, batch_size):
        super().__init__(model)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.metrics = metrics # torch metrics collection
        self.epochs = epochs
        self.batch_size = batch_size

        # TODO this is only for logger testing purposes, change it , add model hyperparameters
        '''
        self.config = {
            "model": self.model.__class__.__name__,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "optimizer": self.optimizer.__class__.__name__,
            "loss_fn": self.loss_fn.__class__.__name__,
            "lr": self.optimizer.param_groups[0]["lr"],
            }
        '''

        # For tracking loss during training
        self.cumulative_loss = 0
        self.processed_samples = 0

        # move to device
        self.model.to(self.device)
        self.metrics.to(self.device)

    def to_dict(self) -> dict:
        return {
            "model": self.model.__class__.__name__,
            "optimizer": self.optimizer.__class__.__name__,
            "loss_fn": self.loss_fn.__class__.__name__,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "device": self.device,
            "lr": self.optimizer.param_groups[0]["lr"], # TODO do i need any other optimizer params?
        }

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"model={repr(self.model)}, "
            f"optimizer={self.optimizer.__class__.__name__}, "
            f"loss_fn={self.loss_fn.__class__.__name__}, "
            f"device={self.device}, "
            f"epochs={self.epochs}, "
            f"batch_size={self.batch_size}"
            f")"
        )

    def __str__(self) -> str:
        return self.__repr__()

    def _before_epoch(self):
        # at the beginning of each epoch
        # 1. set the module in training mode
        self.model.train()     
        # 2.  reset metrics, loss and number of processed samples
        self.metrics.reset()   
        self.cumulative_loss = 0
        self.processed_samples = 0
    
    def _train_batch(self, batch):
        X, y = batch
        X, y = X.to(self.device), y.to(self.device)

        self.optimizer.zero_grad()
        pred = self.model(X)
        loss = self.loss_fn(pred, y)
        loss.backward()
        batch_loss = loss.item()
        self.optimizer.step()
        
        self.metrics.update(pred, y)
        self.cumulative_loss += batch_loss * len(X)
        self.processed_samples += len(X)

        return batch_loss

    def _epoch_results(self):
        loss = self.cumulative_loss/self.processed_samples
        metrics = self.metrics.compute()
        return {"loss": loss, "metrics": metrics}
         

    def fit(self, data: TorchData, log_interval: int | None = None):

        dataloader = DataLoader(
            data.dataset, batch_size=self.batch_size, shuffle=True
        )

        # TODO co z logowaniem tutaj?
        self._before_epoch()
        for batch_idx, (X, y) in enumerate(dataloader):
            X, y = X.to(self.device), y.to(self.device)   # move current batch data to device
            batch_loss = self._train_batch((X, y))

            if log_interval and batch_idx % log_interval == 0:
                logger.info(f"loss: {batch_loss:>7f} [{self.processed_samples}/{len(dataloader.dataset)}]")

        epoch_results = self._epoch_results()
        loss = epoch_results.get('loss')
        metrics = epoch_results.get('metrics')
        logger.info(f"train avg loss: {loss:>7f}") 
        return metrics


    def evaluate(self, data: TorchData): # TODO batch_size as input
        dataloader = DataLoader(
            data.dataset, batch_size=self.batch_size, shuffle=False
        )

        self.model.eval()
        self.metrics.reset()

        cumulative_loss = 0
        with torch.no_grad():
            for X, y in dataloader:
                X, y = X.to(self.device), y.to(self.device)
                pred = self.model(X)
                loss = self.loss_fn(pred, y)
                cumulative_loss += loss.item()
                self.metrics.update(pred, y)

        loss = cumulative_loss/len(dataloader)
        metrics = self.metrics.compute()
        return {"loss": loss, "metrics": metrics}


    def predict(self, data: TorchData):
        dataloader = DataLoader(
            data.dataset, batch_size=self.batch_size, shuffle=False
        )
        
        self.model.eval()

        outputs = []
        with torch.no_grad():
            for batch in dataloader:
                X = batch[0].to(self.device)
                output = self.model(X) # shape: batch_size x model_output_shape
                outputs.append(output.cpu())
        return torch.cat(outputs, dim=0)



# TODO should I use .squeeze() in wrapper or make sure data coming in will be of shape (x,1) ?
# TODO Currently assuming model returning logits and using SIGMOID/SOFTMAX

class PytorchBinaryClassifierWrapper(PytorchWrapper):

    def predict_proba(self, data: TorchData):
        y_logits = super().predict(data)
        return torch.sigmoid(y_logits)

    def predict(self, data: TorchData, p=0.5):
        y_probs =  self.predict_proba(data)
        return (y_probs >= p).int()


class PytorchMulticlasClassifierWrapper(PytorchWrapper):
    
    def predict_proba(self, data: TorchData):
        y_logits = super().predict(data)
        return torch.softmax(y_logits, dim=1)

    def predict(self, data: TorchData, p: float=0.5):
        y_probs =  self.predict_proba(data)
        return torch.argmax(y_probs, dim=1)
