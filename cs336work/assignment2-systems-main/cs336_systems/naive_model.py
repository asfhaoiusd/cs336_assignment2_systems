import torch
import torch.nn as nn
import torch.nn.functional as F

class NaiveModel(torch.nn.Module):
    def __init__(self, input_size = 784, hidden_sizes = [256, 128], num_classes = 10):
        super().__init__()
        layer_sizes = [input_size] + hidden_sizes + [num_classes]
        
        self.layers = nn.ModuleList()
        for i in range(len(layer_sizes) - 1):
            self.layers.append(nn.Linear(layer_sizes[i], layer_sizes[i+1]))
    
    def forward(self, x):
        x = torch.flatten(x, 1)
        
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))

        x = self.layers[-1](x)
        return F.log_softmax(x, dim=1)