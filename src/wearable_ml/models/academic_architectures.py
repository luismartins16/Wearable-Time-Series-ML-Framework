"""Self-contained ports of the functional academic HAR architectures.

The modules preserve the tensor flow and parameter naming of the historical
implementations while removing the runtime dependency on ``torchsensor``.
All public models accept ``[batch, time, channels]`` and return class logits.
"""

from collections import OrderedDict
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as functional
from torch import nn

from .historical_bilstm import HistoricalClassificationHead


def _initialize_recurrent_weights(module: nn.Module) -> None:
    for name, parameter in module.named_parameters():
        if "bias" in name:
            nn.init.constant_(parameter, 0.0)
        elif "weight" in name and parameter.ndim >= 2:
            nn.init.xavier_normal_(parameter)


class HistoricalCnnBackbone(nn.Module):
    """Academic 1D CNN with two optional pooling blocks and global pooling."""

    def __init__(
        self,
        blocks: Sequence[Mapping[str, Any]],
        final_block: Mapping[str, Any],
    ) -> None:
        super().__init__()
        if not blocks:
            raise ValueError("CNN requires at least one convolution block")
        layers = OrderedDict()
        expected_channels = None
        for index, parameters in enumerate(blocks):
            in_channels = int(parameters["in_channels"])
            out_channels = int(parameters["hidden_channels"])
            if expected_channels is not None and in_channels != expected_channels:
                raise ValueError("CNN block channel dimensions are inconsistent")
            kernel_size = int(parameters["kernel_size"])
            layers["conv{}".format(index)] = nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size,
                padding=(kernel_size - 1) // 2,
            )
            layers["bn{}".format(index)] = nn.BatchNorm1d(out_channels)
            layers["relu{}".format(index)] = nn.ReLU()
            if bool(parameters.get("pooling", False)):
                layers["maxpool{}".format(index)] = nn.MaxPool1d(2, stride=2)
            layers["dropout{}".format(index)] = nn.Dropout(float(parameters.get("dropout", 0.0)))
            expected_channels = out_channels
        final_in = int(final_block["in_channels"])
        final_out = int(final_block["hidden_channels"])
        if expected_channels != final_in:
            raise ValueError("Final CNN block input does not match preceding output")
        kernel_size = int(final_block["kernel_size"])
        self.layers = nn.Sequential(layers)
        self.final_conv = nn.Conv1d(
            final_in,
            final_out,
            kernel_size,
            padding=(kernel_size - 1) // 2,
        )
        self.layers.add_module("final_conv", self.final_conv)
        self.layers.add_module("Final dropout", nn.Dropout(float(final_block.get("dropout", 0.0))))
        self.avg_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        values = self.layers(inputs.permute(0, 2, 1))
        return self.avg_pool(values).squeeze(-1)

    def gradcam_target_layer(self) -> nn.Conv1d:
        return self.final_conv


class HistoricalGruBackbone(nn.Module):
    """Academic stacked BiGRU, including its flattened temporal output."""

    def __init__(
        self,
        blocks: Sequence[Mapping[str, Any]],
        *,
        bidirectional: bool = True,
        output_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if not blocks:
            raise ValueError("GRU requires at least one recurrent block")
        self.blocks = nn.ModuleList()
        for index, parameters in enumerate(blocks):
            input_size = int(parameters["input_size"])
            hidden_size = int(parameters["hidden_size"])
            layer_count = int(parameters["num_layers"])
            dropout = float(parameters.get("dropout", 0.0)) if layer_count > 1 else 0.0
            if bidirectional and index == 0:
                recurrent = nn.GRU(
                    input_size,
                    hidden_size * 2,
                    num_layers=layer_count,
                    dropout=dropout,
                    bidirectional=False,
                    batch_first=True,
                )
            elif bidirectional:
                recurrent = nn.GRU(
                    input_size * 2,
                    hidden_size,
                    num_layers=layer_count,
                    dropout=dropout,
                    bidirectional=True,
                    batch_first=True,
                )
            else:
                recurrent = nn.GRU(
                    input_size,
                    hidden_size,
                    num_layers=layer_count,
                    dropout=dropout,
                    bidirectional=False,
                    batch_first=True,
                )
            self.blocks.extend([recurrent, nn.ReLU()])
        self.dropout = nn.Dropout(float(output_dropout))
        _initialize_recurrent_weights(self)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        values = inputs
        for block in self.blocks:
            if isinstance(block, nn.GRU):
                values, _ = block(values)
            else:
                values = block(values)
        return self.dropout(values.reshape(values.shape[0], -1))


class HistoricalCnnLstmBackbone(nn.Module):
    """Academic CNN-BiLSTM feature extractor with configurable fusion."""

    def __init__(
        self,
        cnn_blocks: Sequence[Mapping[str, Any]],
        final_cnn_block: Mapping[str, Any],
        recurrent_blocks: Sequence[Mapping[str, Any]],
        *,
        bidirectional: bool = True,
        fusion_method: str = "concat",
        output_dropout: float = 0.5,
    ) -> None:
        super().__init__()
        if fusion_method not in ("concat", "lstm", "separate"):
            raise ValueError("Unsupported CNN-LSTM fusion method: {}".format(fusion_method))
        cnn = HistoricalCnnBackbone(cnn_blocks, final_cnn_block)
        self.cnn_layers = cnn.layers
        self.final_conv = cnn.final_conv
        cnn_output_size = int(final_cnn_block["hidden_channels"])
        self.lstm_layers = nn.Sequential()
        recurrent_input = cnn_output_size
        recurrent_output = None
        for index, parameters in enumerate(recurrent_blocks):
            hidden_size = int(parameters["hidden_size"])
            layer_count = int(parameters["num_layers"])
            dropout = float(parameters.get("dropout", 0.0)) if layer_count > 1 else 0.0
            if bidirectional and index == 0:
                recurrent = nn.LSTM(
                    recurrent_input,
                    hidden_size * 2,
                    num_layers=layer_count,
                    dropout=dropout,
                    bidirectional=False,
                    batch_first=True,
                )
                recurrent_output = hidden_size * 2
            elif bidirectional:
                recurrent = nn.LSTM(
                    recurrent_input,
                    hidden_size,
                    num_layers=layer_count,
                    dropout=dropout,
                    bidirectional=True,
                    batch_first=True,
                )
                recurrent_output = hidden_size * 2
            else:
                recurrent = nn.LSTM(
                    recurrent_input,
                    hidden_size,
                    num_layers=layer_count,
                    dropout=dropout,
                    bidirectional=False,
                    batch_first=True,
                )
                recurrent_output = hidden_size
            self.lstm_layers.add_module("lstm{}".format(index), recurrent)
            recurrent_input = recurrent_output
        self.dropout_layer = nn.Dropout(float(output_dropout))
        self.fusion_method = fusion_method
        if fusion_method == "separate":
            self.cnn_fc = nn.Linear(cnn_output_size, 64)
            self.lstm_fc = nn.Linear(int(recurrent_output), 64)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        cnn_features = self.cnn_layers(inputs.permute(0, 2, 1))
        recurrent = cnn_features.permute(0, 2, 1)
        for layer in self.lstm_layers:
            recurrent, _ = layer(recurrent)
        recurrent = self.dropout_layer(recurrent)
        if self.fusion_method == "concat":
            return torch.cat((cnn_features.permute(0, 2, 1), recurrent), dim=-1).mean(dim=1)
        if self.fusion_method == "lstm":
            return recurrent.mean(dim=1)
        cnn_vector = self.cnn_fc(cnn_features.mean(dim=2))
        recurrent_vector = self.lstm_fc(recurrent[:, -1, :])
        return torch.cat((cnn_vector, recurrent_vector), dim=1)

    def gradcam_target_layer(self) -> nn.Conv1d:
        return self.final_conv


class HistoricalTransformerBackbone(nn.Module):
    """Academic Transformer encoder with robust batch-size-one pooling."""

    def __init__(
        self,
        parameters: Mapping[str, Any],
        *,
        output_class_count: int,
    ) -> None:
        super().__init__()
        input_size = int(parameters["input_size"])
        embedding_size = int(parameters["input_hidden_size"])
        feedforward_size = int(parameters["hidden_size"])
        head_count = int(parameters["num_heads"])
        if embedding_size % head_count != 0:
            raise ValueError("Transformer embedding size must be divisible by num_heads")
        self.input_proj = nn.Sequential(nn.Linear(input_size, embedding_size), nn.ReLU())
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_size,
            nhead=head_count,
            dim_feedforward=feedforward_size,
            dropout=float(parameters.get("dropout", 0.0)),
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=int(parameters["num_layers"])
        )
        self.dropout = nn.Dropout(float(parameters.get("dropout", 0.0)))
        # Preserved for historical checkpoint compatibility; classification is
        # performed by the shared external head, as in RunAiInterface.
        self.fc = nn.Linear(feedforward_size, int(output_class_count))
        self.layer_norm = nn.LayerNorm(feedforward_size)

    def forward(self, inputs: torch.Tensor):
        projected = self.input_proj(inputs.permute(1, 0, 2))
        encoded = self.transformer_encoder(projected).permute(1, 0, 2)
        features = functional.avg_pool1d(
            encoded.transpose(1, 2), kernel_size=encoded.shape[1]
        ).squeeze(-1)
        features = self.dropout(features)
        return features, projected


def build_historical_cnn(
    cnn_blocks: Sequence[Mapping[str, Any]],
    final_cnn_block: Mapping[str, Any],
    classification_blocks: Sequence[Mapping[str, Any]],
    *,
    class_count: int,
) -> nn.Module:
    return nn.Sequential(
        HistoricalCnnBackbone(cnn_blocks, final_cnn_block),
        HistoricalClassificationHead(classification_blocks, class_count),
    )


def build_historical_bigru(
    recurrent_blocks: Sequence[Mapping[str, Any]],
    classification_blocks: Sequence[Mapping[str, Any]],
    *,
    class_count: int,
    bidirectional: bool = True,
    output_dropout: float = 0.2,
) -> nn.Module:
    return nn.Sequential(
        HistoricalGruBackbone(
            recurrent_blocks,
            bidirectional=bidirectional,
            output_dropout=output_dropout,
        ),
        HistoricalClassificationHead(classification_blocks, class_count),
    )


def build_historical_cnn_bilstm(
    cnn_blocks: Sequence[Mapping[str, Any]],
    final_cnn_block: Mapping[str, Any],
    recurrent_blocks: Sequence[Mapping[str, Any]],
    classification_blocks: Sequence[Mapping[str, Any]],
    *,
    class_count: int,
    bidirectional: bool = True,
    fusion_method: str = "concat",
    output_dropout: float = 0.5,
) -> nn.Module:
    return nn.Sequential(
        HistoricalCnnLstmBackbone(
            cnn_blocks,
            final_cnn_block,
            recurrent_blocks,
            bidirectional=bidirectional,
            fusion_method=fusion_method,
            output_dropout=output_dropout,
        ),
        HistoricalClassificationHead(classification_blocks, class_count),
    )


def build_historical_transformer(
    transformer_block: Mapping[str, Any],
    classification_blocks: Sequence[Mapping[str, Any]],
    *,
    class_count: int,
) -> nn.Module:
    return nn.Sequential(
        HistoricalTransformerBackbone(
            transformer_block,
            output_class_count=class_count,
        ),
        HistoricalClassificationHead(classification_blocks, class_count),
    )
