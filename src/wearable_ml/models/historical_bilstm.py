"""Self-contained implementation of the historical wearable BiLSTM.

Module and parameter names intentionally match the academic ``torchsensor``
implementation so existing compatible state dictionaries remain loadable.
"""

from typing import Any, Mapping, Sequence

import torch
from torch import nn


class HistoricalLstmBackbone(nn.Module):
    """Stacked recurrent backbone used by the academic CustomLSTM model."""

    def __init__(
        self,
        blocks: Sequence[Mapping[str, Any]],
        *,
        bidirectional: bool = True,
        pooling: bool = True,
    ) -> None:
        super().__init__()
        if not blocks:
            raise ValueError("At least one recurrent block is required")
        self.blocks = nn.ModuleList()
        self.pooling_enabled = bool(pooling)
        for index, parameters in enumerate(blocks):
            input_size = int(parameters["input_size"])
            hidden_size = int(parameters["hidden_size"])
            if bidirectional and index == 0:
                recurrent = nn.LSTM(
                    input_size,
                    hidden_size * 2,
                    num_layers=int(parameters["num_layers"]),
                    bidirectional=False,
                    batch_first=True,
                )
            elif bidirectional:
                recurrent = nn.LSTM(
                    input_size * 2,
                    hidden_size,
                    num_layers=int(parameters["num_layers"]),
                    bidirectional=True,
                    batch_first=True,
                )
            else:
                recurrent = nn.LSTM(
                    input_size,
                    hidden_size,
                    num_layers=int(parameters["num_layers"]),
                    bidirectional=False,
                    batch_first=True,
                )
            self.blocks.extend([recurrent, nn.Tanh(), nn.Dropout(float(parameters["dropout"]))])
        self.pooling = nn.AdaptiveAvgPool1d(1) if pooling else None
        self.dropout_layer = nn.Dropout(float(blocks[-1]["dropout"]))
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for name, parameter in self.named_parameters():
            if "bias" in name:
                nn.init.constant_(parameter, 0.0)
            elif "weight" in name and parameter.ndim >= 2:
                nn.init.xavier_normal_(parameter)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        values = inputs
        for block in self.blocks:
            if isinstance(block, nn.LSTM):
                values, _ = block(values)
            else:
                values = block(values)
        if self.pooling is not None:
            values = self.pooling(values.permute(0, 2, 1)).reshape(values.shape[0], -1)
        else:
            values = values.reshape(values.shape[0], -1)
        return self.dropout_layer(values)


class HistoricalClassificationHead(nn.Module):
    """Fully connected head with academic-compatible parameter names."""

    def __init__(self, layers: Sequence[Mapping[str, Any]], class_count: int) -> None:
        super().__init__()
        if not layers:
            raise ValueError("At least one classification block is required")
        modules = []
        output_size = None
        for index, parameters in enumerate(layers):
            output_size = int(parameters["output_size"])
            modules.append(
                ("fc{}".format(index), nn.Linear(int(parameters["input_size"]), output_size))
            )
            activation = str(parameters["activation"]).lower()
            if activation == "relu":
                activation_module = nn.ReLU()
            elif activation == "sigmoid":
                activation_module = nn.Sigmoid()
            elif activation == "softmax":
                activation_module = nn.Softmax(dim=1)
            else:
                raise ValueError("Unsupported activation: {}".format(activation))
            modules.append(("{}_{}".format(activation, index), activation_module))
            modules.append(("dropout{}".format(index), nn.Dropout(float(parameters["dropout"]))))
        self.layers = nn.Sequential()
        for name, module in modules:
            self.layers.add_module(name, module)
        self.classifier = nn.Linear(int(output_size), int(class_count))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if isinstance(inputs, tuple):
            inputs = inputs[0]
        return self.classifier(self.layers(inputs))


def build_historical_bilstm(
    recurrent_blocks: Sequence[Mapping[str, Any]],
    classification_blocks: Sequence[Mapping[str, Any]],
    *,
    class_count: int,
    bidirectional: bool = True,
    pooling: bool = True,
) -> nn.Module:
    return nn.Sequential(
        HistoricalLstmBackbone(
            recurrent_blocks,
            bidirectional=bidirectional,
            pooling=pooling,
        ),
        HistoricalClassificationHead(classification_blocks, class_count),
    )
