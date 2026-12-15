import pytest
import torch
from layers.base import BaseOP, OPList, StateLessOP
from layers.linear import Linear

pytestmark = pytest.mark.cpu


class Model(BaseOP):
    def __init__(self):
        super().__init__()
        self.layers = OPList([Linear(3, 2, bias=True), Linear(2, 1)])
        self.stateless = StateLessOP()
        self._scratch = torch.zeros(1)

    def forward(self, x):
        return self.layers(x)


def test_nested_state_dict_and_forward():
    model = Model()
    checkpoint = {
        "model.layers.0.weight": torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        "model.layers.0.bias": torch.tensor([10.0, 20.0]),
        "model.layers.1.weight": torch.tensor([[2.0, -1.0]]),
    }
    model.load_state_dict(checkpoint.copy(), prefix="model")
    state = model.state_dict(prefix="model")
    assert state.keys() == checkpoint.keys()
    for name, expected in checkpoint.items():
        torch.testing.assert_close(state[name], expected)
    assert list(model.layers) == [model.layers[0], model.layers[1]]
    assert len(model.layers) == 2
    assert model.stateless.state_dict() == {}
    torch.testing.assert_close(model(torch.ones(1, 3)), torch.tensor([[-3.0]]))


@pytest.mark.parametrize(("checkpoint", "error"), [
    ({}, "Missing key in state_dict: weight"),
    ({"weight": torch.zeros(2, 2)}, "Shape mismatch for weight"),
    ({"weight": torch.zeros(2, 3), "other": torch.zeros(1)}, "Unexpected keys"),
])
def test_invalid_checkpoint(checkpoint, error):
    with pytest.raises(RuntimeError, match=error):
        Linear(3, 2).load_state_dict(checkpoint.copy())


def test_stateless_rejects_weights():
    with pytest.raises(RuntimeError, match="Unexpected keys"):
        StateLessOP().load_state_dict({"weight": torch.ones(1)})
