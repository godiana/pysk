
from torch import nn


class TinyModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x)
        
    
class TinyBinaryClassifier(nn.Module):

    def __init__(self, input_dim=100):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)  
        )

    def forward(self, x):
        return self.net(x)