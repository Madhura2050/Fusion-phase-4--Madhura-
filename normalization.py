import torch.nn as nn

from fusion.exceptions import ConfigError


def get_normalization(norm_type: str, **kwargs):
    norm_type = norm_type.lower()
    if norm_type == "batch":
        return nn.BatchNorm1d(num_features=kwargs["num_features"])
    elif norm_type == "layer":
        return nn.LayerNorm(normalized_shape=kwargs["normalized_shape"])
    elif norm_type == "group":
        return nn.GroupNorm(
            num_groups=kwargs["num_groups"], num_channels=kwargs["num_channels"]
        )
    else:
        raise ConfigError(
            f"Unsupported normalization type: '{norm_type}'. "
            f"Supported types are: batch, layer, group"
        )
