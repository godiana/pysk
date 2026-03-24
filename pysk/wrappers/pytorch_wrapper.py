import torch
from logzero import logger

from ml_fight.anomaly.oop.wrappers.model_wrapper import ModelWrapper

# TODO problem with my idea, optimizer and metrics (and model ) are not stateless, so using them across models is bad idea
# TODO make two types of training configs ??

class PytorchWrapper(ModelWrapper):

    # TODO do i want to create it from config ?
    def __init__(self, model, optimizer, loss_fn, device, metrics, epochs=1, log_interval=None):
        super().__init__(model)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.metrics = metrics
        self.epochs = epochs
        self.log_interval = log_interval

        # move to device
        self.model.to(self.device)
        self.metrics.to(self.device)

    
    def train_epoch(self, dataloader):
        
        self.model.train()     # set the module in training mode.
        self.metrics.reset()   # reset metrics at the beginning of the epoch

        cumulative_loss = 0
        processed_samples = 0

        for batch_idx, (X, y) in enumerate(dataloader):
            X, y = X.to(self.device), y.to(self.device)   # move current batch data to device
            
            self.optimizer.zero_grad()    # reset the gradients
            pred = self.model(X)     # make prediction using model - forward pass
            loss = self.loss_fn(pred, y)     # compute loss
            loss.backward()     # compute gradient of loss with respect to parameters
            self.optimizer.step()    # update parameters
            self.metrics.update(pred, y)
            
            cumulative_loss += loss.item() * len(X)
            processed_samples += len(X)
            if self.log_interval and batch_idx % self.log_interval == 0:
                logger.info(f"loss: {loss.item():>7f} [{processed_samples}/{len(dataloader.dataset)}]")

        logger.info(f"train avg loss: {cumulative_loss/processed_samples:>7f}") 

        results = self.metrics.compute()
        return results


    def evaluate(self, dataloader):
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
        logger.info(f"test avg loss: {cumulative_loss/len(dataloader):>7f}")

        results = self.metrics.compute()
        return results


    def fit(self, train_dataloader, val_dataloader):
        for epoch in range(self.epochs):
            train_results = self.train_epoch(train_dataloader)
            val_results = self.evaluate(val_dataloader)
            return train_results, val_results


    def predict(self, dataloader):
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
    def __init__(self, model, optimizer, loss_fn, device, metrics, epochs=1, log_interval=None):
        super().__init__(model, optimizer, loss_fn, device, metrics, epochs, log_interval)

    def predict_proba(self, dataloader):
        y_logits = super().predict(dataloader)
        return torch.sigmoid(y_logits)

    def predict(self, dataloader, p=0.5):
        y_probs =  self.predict_proba(dataloader)
        return (y_probs >= p).int()


class PytorchMulticlasClassifierWrapper(PytorchWrapper):
    def __init__(self, model, optimizer, loss_fn, device, metrics, epochs=1, log_interval=None):
        super().__init__(model, optimizer, loss_fn, device, metrics, epochs, log_interval)
    
    def predict_proba(self, dataloader):
        y_logits = super().predict(dataloader)
        return torch.softmax(y_logits, dim=1)

    def predict(self, dataloader, p=0.5):
        y_probs =  self.predict_proba(dataloader)
        return torch.argmax(y_probs, dim=1)
