"""Strict model-construction contracts with unambiguous parameter names."""

from copy import deepcopy
from typing import Any, Dict, Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field, PositiveInt


class ModelSpecification(BaseModel):
    """Complete input to the model factory; no training state is included."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    architecture_name: str = Field(min_length=1)
    input_channel_count: PositiveInt
    output_class_count: PositiveInt
    sequence_length_samples: PositiveInt
    architecture_parameters: Dict[str, Any]


def historical_bilstm_specification(
    *,
    input_channel_count: int = 8,
    output_class_count: int = 8,
    sequence_length_samples: int = 100,
    dropout_probability: float = 0.0,
) -> ModelSpecification:
    """Return the BiLSTM architecture used by the current HAR experiments."""

    recurrent_blocks = [
        {
            "input_size": input_channel_count,
            "hidden_size": 64,
            "num_layers": 1,
            "dropout": dropout_probability,
        },
        {
            "input_size": 64,
            "hidden_size": 128,
            "num_layers": 1,
            "dropout": dropout_probability,
        },
    ]
    classification_blocks = [
        {
            "input_size": 256,
            "output_size": 64,
            "activation": "relu",
            "dropout": dropout_probability,
        }
    ]
    return ModelSpecification(
        architecture_name="custom_bilstm",
        input_channel_count=input_channel_count,
        output_class_count=output_class_count,
        sequence_length_samples=sequence_length_samples,
        architecture_parameters={
            "recurrent_blocks": recurrent_blocks,
            "classification_blocks": classification_blocks,
            "bidirectional": True,
            "pooling": True,
        },
    )


ACADEMIC_ARCHITECTURE_ALIASES = {
    "custom_bilstm": "custom_bilstm",
    "customlstm": "custom_bilstm",
    "custom_cnn": "custom_cnn",
    "customcnn": "custom_cnn",
    "custom_bigru": "custom_bigru",
    "customgru": "custom_bigru",
    "cnn_bilstm": "cnn_bilstm",
    "cnn_lstm": "cnn_bilstm",
    "cnn-lstm": "cnn_bilstm",
    "transformer_encoder": "transformer_encoder",
    "transformer": "transformer_encoder",
}


def _classification_blocks(input_size: int, dropout_probability: float):
    return [
        {
            "input_size": int(input_size),
            "output_size": 64,
            "activation": "relu",
            "dropout": float(dropout_probability),
        }
    ]


def academic_har_model_specification(
    architecture_name: str,
    *,
    input_channel_count: int = 8,
    output_class_count: int = 8,
    sequence_length_samples: int = 100,
    dropout_probability: float = 0.0,
    parameter_overrides: Optional[Mapping[str, Any]] = None,
) -> ModelSpecification:
    """Return a complete specification for a functional academic model.

    Defaults reproduce ``RunAiInterface/Leave-P-Out_GSCV.py``. Overrides replace
    complete top-level fields to avoid similarly named, partially applied values.
    """

    requested = str(architecture_name).strip().lower()
    try:
        canonical = ACADEMIC_ARCHITECTURE_ALIASES[requested]
    except KeyError as error:
        raise ValueError(
            "Unsupported academic architecture {!r}; available={}".format(
                architecture_name,
                sorted(set(ACADEMIC_ARCHITECTURE_ALIASES.values())),
            )
        ) from error
    if canonical == "custom_bilstm":
        base = historical_bilstm_specification(
            input_channel_count=input_channel_count,
            output_class_count=output_class_count,
            sequence_length_samples=sequence_length_samples,
            dropout_probability=dropout_probability,
        )
        parameters = deepcopy(base.architecture_parameters)
    elif canonical == "custom_cnn":
        parameters = {
            "cnn_blocks": [
                {
                    "in_channels": input_channel_count,
                    "hidden_channels": 64,
                    "kernel_size": 3,
                    "dropout": dropout_probability,
                    "pooling": True,
                },
                {
                    "in_channels": 64,
                    "hidden_channels": 128,
                    "kernel_size": 3,
                    "dropout": dropout_probability,
                    "pooling": True,
                },
            ],
            "final_cnn_block": {
                "in_channels": 128,
                "hidden_channels": 256,
                "kernel_size": 3,
                "dropout": dropout_probability,
            },
            "classification_blocks": _classification_blocks(256, dropout_probability),
        }
    elif canonical == "custom_bigru":
        parameters = {
            "recurrent_blocks": [
                {
                    "input_size": input_channel_count,
                    "hidden_size": 256,
                    "num_layers": 1,
                    "dropout": dropout_probability,
                },
                {
                    "input_size": 256,
                    "hidden_size": 128,
                    "num_layers": 1,
                    "dropout": dropout_probability,
                },
            ],
            "classification_blocks": _classification_blocks(
                sequence_length_samples * 128 * 2, dropout_probability
            ),
            "bidirectional": True,
            "output_dropout": 0.2,
        }
    elif canonical == "cnn_bilstm":
        parameters = {
            "cnn_blocks": [
                {
                    "in_channels": input_channel_count,
                    "hidden_channels": 64,
                    "kernel_size": 3,
                    "dropout": dropout_probability,
                    "pooling": True,
                },
                {
                    "in_channels": 64,
                    "hidden_channels": 128,
                    "kernel_size": 3,
                    "dropout": dropout_probability,
                    "pooling": True,
                },
            ],
            "final_cnn_block": {
                "in_channels": 128,
                "hidden_channels": 256,
                "kernel_size": 3,
                "dropout": dropout_probability,
            },
            "recurrent_blocks": [
                {
                    "input_size": 256,
                    "hidden_size": 64,
                    "num_layers": 1,
                    "dropout": dropout_probability,
                },
                {
                    "input_size": 64,
                    "hidden_size": 128,
                    "num_layers": 1,
                    "dropout": dropout_probability,
                },
            ],
            "classification_blocks": _classification_blocks(512, dropout_probability),
            "bidirectional": True,
            "fusion_method": "concat",
            "output_dropout": 0.5,
        }
    else:
        parameters = {
            "transformer_block": {
                "input_size": input_channel_count,
                "input_hidden_size": 256,
                "hidden_size": 256,
                "num_heads": 8,
                "num_layers": 6,
                "dropout": dropout_probability,
            },
            "classification_blocks": _classification_blocks(256, dropout_probability),
        }
    parameters.update(deepcopy(dict(parameter_overrides or {})))
    return ModelSpecification(
        architecture_name=canonical,
        input_channel_count=input_channel_count,
        output_class_count=output_class_count,
        sequence_length_samples=sequence_length_samples,
        architecture_parameters=parameters,
    )
