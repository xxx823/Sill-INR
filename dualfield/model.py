"""Independent six-input GeoINR-style heads for the frozen A0-G protocol."""
import torch
from torch import nn

class Perceptron(nn.Module):
    def __init__(self, a, b, is_last=False):
        super().__init__()
        self.linear=nn.Linear(a,b)
        self.is_last=is_last
        self.activation=nn.Softplus(beta=30.0)
        nn.init.kaiming_uniform_(self.linear.weight, mode="fan_in", nonlinearity="relu")
    def forward(self,x):
        x=self.linear(x)
        return x if self.is_last else self.activation(x)

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(Perceptron(6,256),Perceptron(256,256),Perceptron(256,256),Perceptron(256,1,is_last=True))

class DualField(nn.Module):
    def __init__(self, q_center=0., q_scale=1.):
        super().__init__()
        if not float(q_scale)>0: raise ValueError("q_scale must be positive")
        self.series_heads=nn.ModuleList([Head(),Head()])
        self.register_buffer("q_center",torch.tensor(float(q_center),dtype=torch.float32))
        self.register_buffer("q_scale",torch.tensor(float(q_scale),dtype=torch.float32))
    def forward(self,xyz,_unused=None):
        coords=xyz.clone().detach().requires_grad_(True)
        inputs=torch.cat((coords,torch.zeros_like(coords)),dim=1)
        return torch.cat([head.net(inputs) for head in self.series_heads],dim=1),coords
