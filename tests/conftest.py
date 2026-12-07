import pytest
import torch


def pytest_runtest_setup(item):
    if item.get_closest_marker("distributed") and torch.cuda.device_count() < 2:
        pytest.skip("需要至少两张可见的 CUDA GPU")
    if item.get_closest_marker("cuda") and not torch.cuda.is_available():
        pytest.skip("需要一张可见的 CUDA GPU")


@pytest.fixture(params=[
    pytest.param("cpu", marks=pytest.mark.cpu),
    pytest.param("cuda:0", marks=pytest.mark.cuda),
])
def device(request):
    return torch.device(request.param)


@pytest.fixture
def rng():
    return torch.Generator().manual_seed(0)


@pytest.fixture(params=[torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def cuda_dtype(request):
    if request.param == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("当前 CUDA GPU 不支持 BF16")
    return request.param
