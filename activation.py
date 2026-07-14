import torch.nn as nn

from fusion.exceptions import ConfigError

_ACTIVATION_MAP = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
    "leaky_relu": nn.LeakyReLU,
    "elu": nn.ELU,
    "swish": nn.SiLU,
}


def get_activation(name: str):
    name = name.lower()
    activation_cls = _ACTIVATION_MAP.get(name)
    if activation_cls is None:
        supported = ", ".join(sorted(_ACTIVATION_MAP.keys()))
        raise ConfigError(
            f"Unsupported activation function: '{name}'. "
            f"Supported activations are: {supported}"
        )
    return activation_cls()
