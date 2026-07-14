import pytest
import torch


@pytest.fixture(autouse=True)
def set_random_seed():
    torch.manual_seed(42)
    yield
