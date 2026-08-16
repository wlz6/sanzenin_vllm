import torch
from base import BaseOP,OPList
class Linear(BaseOP):
    def __init__(self):
        self.weight = torch.empty(2, 3)

    def forward(self, x):
        return x


class Model(BaseOP):
    def __init__(self):
        self.layers = OPList([Linear(), Linear()])
        self._name = "demo"

    def forward(self, x):
        for layer in self.layers.op_list:
            x = layer.forward(x)
        return x


model = Model()
print(model.state_dict().keys())