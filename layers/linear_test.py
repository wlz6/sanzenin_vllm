import linear as linear_module
import torch
import torch.nn.functional as F
from linear import ColumnParallelLinear, Linear, MergedColumnParallelLinear, RowParallelLinear


def test_linear() -> None:
    linear = Linear(3, 2, bias=True)
    linear.load_state_dict(
        {
            "weight": torch.tensor(
                [
                    [1.0, 2.0, 3.0],
                    [4.0, 5.0, 6.0],
                ]
            ),
            "bias": torch.tensor([10.0, 20.0]),
        }
    )

    x = torch.tensor([[1.0, 1.0, 1.0]])
    torch.testing.assert_close(linear(x), torch.tensor([[16.0, 35.0]]))


def test_column_parallel_load(rank: int) -> None:
    # 暂时不启动真正的分布式进程，模拟一个两卡 TP 环境。
    linear_module.get_tp_rank = lambda: rank
    linear_module.get_tp_size = lambda: 2

    layer = ColumnParallelLinear(3, 4, bias=True)
    full_weight = torch.tensor(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
            [10.0, 11.0, 12.0],
        ]
    )
    full_bias = torch.tensor([10.0, 20.0, 30.0, 40.0])

    layer.load_state_dict({"weight": full_weight, "bias": full_bias})

    local_output_size = 2
    start = rank * local_output_size
    torch.testing.assert_close(
        layer.weight,
        full_weight[start : start + local_output_size],
    )
    torch.testing.assert_close(
        layer.bias,
        full_bias[start : start + local_output_size],
    )


def test_row_parallel_load_and_forward() -> None:
    """模拟两张卡：验证 dim=1 切分、求和通信和 bias 的加入时机。"""
    linear_module.get_tp_size = lambda: 2
    full_weight = torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
        ]
    )
    full_bias = torch.tensor([10.0, 20.0])
    full_input = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

    layers = []
    for rank in range(2):
        linear_module.get_tp_rank = lambda rank=rank: rank
        layer = RowParallelLinear(4, 2, bias=True)
        layer.load_state_dict(
            {"weight": full_weight.clone(), "bias": full_bias.clone()}
        )
        torch.testing.assert_close(
            layer.weight, full_weight[:, rank * 2 : (rank + 1) * 2]
        )
        torch.testing.assert_close(layer.bias, full_bias)
        layers.append(layer)

    local_outputs = [
        F.linear(full_input[:, rank * 2 : (rank + 1) * 2], layer.weight)
        for rank, layer in enumerate(layers)
    ]
    expected_without_bias = local_outputs[0] + local_outputs[1]
    expected = expected_without_bias + full_bias

    all_reduce_calls = []

    def fake_all_reduce(output: torch.Tensor) -> None:
        all_reduce_calls.append(output.clone())
        output.copy_(expected_without_bias)

    original_all_reduce = linear_module.dist.all_reduce
    linear_module.dist.all_reduce = fake_all_reduce
    try:
        for rank, layer in enumerate(layers):
            local_input = full_input[:, rank * 2 : (rank + 1) * 2]
            torch.testing.assert_close(layer(local_input), expected)
    finally:
        linear_module.dist.all_reduce = original_all_reduce

    torch.testing.assert_close(all_reduce_calls[0], local_outputs[0])
    torch.testing.assert_close(all_reduce_calls[1], local_outputs[1])


def test_merged_column_parallel_load(rank: int) -> None:
    linear_module.get_tp_rank = lambda: rank
    linear_module.get_tp_size = lambda: 2

    layer = MergedColumnParallelLinear(3, output_sizes=[4, 4], bias=True)
    gate_weight = torch.tensor(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]
    )
    up_weight = torch.tensor(
        [[13.0, 14.0, 15.0], [16.0, 17.0, 18.0], [19.0, 20.0, 21.0], [22.0, 23.0, 24.0]]
    )
    gate_bias = torch.tensor([1.0, 2.0, 3.0, 4.0])
    up_bias = torch.tensor([5.0, 6.0, 7.0, 8.0])

    layer.load_state_dict(
        {
            "weight": torch.cat([gate_weight, up_weight], dim=0),
            "bias": torch.cat([gate_bias, up_bias], dim=0),
        }
    )

    start = rank * 2
    torch.testing.assert_close(
        layer.weight,
        torch.cat([gate_weight[start : start + 2], up_weight[start : start + 2]], dim=0),
    )
    torch.testing.assert_close(
        layer.bias,
        torch.cat([gate_bias[start : start + 2], up_bias[start : start + 2]], dim=0),
    )


if __name__ == "__main__":
    test_linear()
    test_column_parallel_load(rank=0)
    test_column_parallel_load(rank=1)
    test_row_parallel_load_and_forward()
    test_merged_column_parallel_load(rank=0)
    test_merged_column_parallel_load(rank=1)
    print("All linear tests passed.")
