"""Typed declarative architecture variants compiled into model specifications."""

from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from wearable_ml.registry.hashing import hash_file

from .specifications import ModelSpecification

CanonicalArchitecture = Literal[
    "custom_bilstm",
    "custom_cnn",
    "custom_bigru",
    "cnn_bilstm",
    "transformer_encoder",
]


BASELINE_VARIANTS = {
    "custom_bilstm": "bilstm_baseline",
    "custom_cnn": "cnn_baseline",
    "custom_bigru": "bigru_baseline",
    "cnn_bilstm": "cnn_bilstm_baseline",
    "transformer_encoder": "transformer_baseline",
}


class StrictVariantModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class BilstmParameters(StrictVariantModel):
    hidden_sizes: List[PositiveInt] = Field(min_length=1)
    num_layers: List[PositiveInt] = Field(min_length=1)
    classification_hidden_sizes: List[PositiveInt] = Field(min_length=1)
    bidirectional: bool = True
    pooling: bool = True

    @model_validator(mode="after")
    def aligned_recurrent_blocks(self):
        if len(self.hidden_sizes) != len(self.num_layers):
            raise ValueError("hidden_sizes and num_layers must have equal lengths")
        return self


class BigruParameters(StrictVariantModel):
    hidden_sizes: List[PositiveInt] = Field(min_length=1)
    num_layers: List[PositiveInt] = Field(min_length=1)
    classification_hidden_sizes: List[PositiveInt] = Field(min_length=1)
    bidirectional: bool = True
    output_dropout: float = Field(default=0.2, ge=0.0, lt=1.0)

    @model_validator(mode="after")
    def aligned_recurrent_blocks(self):
        if len(self.hidden_sizes) != len(self.num_layers):
            raise ValueError("hidden_sizes and num_layers must have equal lengths")
        return self


class CnnParameters(StrictVariantModel):
    hidden_channels: List[PositiveInt] = Field(min_length=2)
    kernel_sizes: List[PositiveInt] = Field(min_length=2)
    pooling: List[bool] = Field(min_length=1)
    classification_hidden_sizes: List[PositiveInt] = Field(min_length=1)

    @model_validator(mode="after")
    def aligned_convolution_blocks(self):
        if len(self.hidden_channels) != len(self.kernel_sizes):
            raise ValueError("hidden_channels and kernel_sizes must have equal lengths")
        if len(self.pooling) != len(self.hidden_channels) - 1:
            raise ValueError("pooling must describe every non-final CNN block")
        if any(value % 2 == 0 for value in self.kernel_sizes):
            raise ValueError("CNN kernel sizes must be odd to preserve sequence alignment")
        return self


class CnnBilstmParameters(StrictVariantModel):
    cnn_hidden_channels: List[PositiveInt] = Field(min_length=2)
    cnn_kernel_sizes: List[PositiveInt] = Field(min_length=2)
    cnn_pooling: List[bool] = Field(min_length=1)
    recurrent_hidden_sizes: List[PositiveInt] = Field(min_length=1)
    recurrent_num_layers: List[PositiveInt] = Field(min_length=1)
    classification_hidden_sizes: List[PositiveInt] = Field(min_length=1)
    bidirectional: bool = True
    fusion_method: Literal["concat", "lstm", "separate"] = "concat"
    output_dropout: float = Field(default=0.5, ge=0.0, lt=1.0)

    @model_validator(mode="after")
    def aligned_blocks(self):
        if len(self.cnn_hidden_channels) != len(self.cnn_kernel_sizes):
            raise ValueError("cnn_hidden_channels and cnn_kernel_sizes must have equal lengths")
        if len(self.cnn_pooling) != len(self.cnn_hidden_channels) - 1:
            raise ValueError("cnn_pooling must describe every non-final CNN block")
        if any(value % 2 == 0 for value in self.cnn_kernel_sizes):
            raise ValueError("CNN kernel sizes must be odd")
        if len(self.recurrent_hidden_sizes) != len(self.recurrent_num_layers):
            raise ValueError(
                "recurrent_hidden_sizes and recurrent_num_layers must have equal lengths"
            )
        return self


class TransformerParameters(StrictVariantModel):
    embedding_size: PositiveInt
    feedforward_size: PositiveInt
    num_heads: PositiveInt
    num_layers: PositiveInt
    classification_hidden_sizes: List[PositiveInt] = Field(min_length=1)

    @model_validator(mode="after")
    def heads_divide_embedding(self):
        if self.embedding_size % self.num_heads != 0:
            raise ValueError("embedding_size must be divisible by num_heads")
        return self


class ArchitectureVariant(StrictVariantModel):
    schema_version: Literal["1.0"]
    variant_name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    architecture: CanonicalArchitecture
    description: str = Field(min_length=1)
    is_baseline: bool
    reference_variant: Optional[str] = None
    changed_factor: Optional[str] = None
    parameters: Dict[str, Any]

    @model_validator(mode="after")
    def validate_ablation_metadata(self):
        if self.is_baseline:
            if self.reference_variant is not None or self.changed_factor is not None:
                raise ValueError("Baseline variants cannot declare ablation metadata")
        elif not self.reference_variant or not self.changed_factor:
            raise ValueError("Ablation variants require reference_variant and changed_factor")
        parameter_model(self)
        return self


def parameter_model(variant: ArchitectureVariant):
    models = {
        "custom_bilstm": BilstmParameters,
        "custom_bigru": BigruParameters,
        "custom_cnn": CnnParameters,
        "cnn_bilstm": CnnBilstmParameters,
        "transformer_encoder": TransformerParameters,
    }
    return models[variant.architecture].model_validate(variant.parameters)


def load_architecture_variant(path: Path) -> Tuple[ArchitectureVariant, str]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError("Architecture variant does not exist: {}".format(source))
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("Architecture variant root must be a mapping")
    variant = ArchitectureVariant.model_validate(payload)
    if source.stem != variant.variant_name:
        raise ValueError(
            "Variant filename and variant_name differ: {} != {}".format(
                source.stem, variant.variant_name
            )
        )
    return variant, hash_file(source)


def resolve_variant_path(
    variants_directory: Path,
    *,
    architecture: str,
    variant_name: str,
) -> Path:
    canonical = str(architecture).strip().lower()
    requested = str(variant_name).strip().lower()
    if requested == "baseline":
        try:
            requested = BASELINE_VARIANTS[canonical]
        except KeyError as error:
            raise ValueError("No baseline variant for {}".format(canonical)) from error
    path = Path(variants_directory).resolve() / "{}.yaml".format(requested)
    variant, _ = load_architecture_variant(path)
    if variant.architecture != canonical:
        raise ValueError(
            "Variant {} belongs to {}, not {}".format(
                variant.variant_name, variant.architecture, canonical
            )
        )
    return path


def _classification_blocks(
    input_size: int,
    hidden_sizes: List[int],
    dropout_probability: float,
) -> List[Dict[str, Any]]:
    blocks = []
    current = int(input_size)
    for hidden in hidden_sizes:
        blocks.append(
            {
                "input_size": current,
                "output_size": int(hidden),
                "activation": "relu",
                "dropout": float(dropout_probability),
            }
        )
        current = int(hidden)
    return blocks


def _recurrent_blocks(
    input_size: int,
    hidden_sizes: List[int],
    num_layers: List[int],
    dropout_probability: float,
    bidirectional: bool,
) -> List[Dict[str, Any]]:
    blocks = []
    current = int(input_size)
    for hidden, layer_count in zip(hidden_sizes, num_layers):
        blocks.append(
            {
                "input_size": current,
                "hidden_size": int(hidden),
                "num_layers": int(layer_count),
                "dropout": float(dropout_probability),
            }
        )
        current = int(hidden)
    return blocks


def _cnn_parameters(
    input_channels: int,
    hidden_channels: List[int],
    kernel_sizes: List[int],
    pooling: List[bool],
    dropout_probability: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    blocks = []
    current = int(input_channels)
    for output, kernel, use_pooling in zip(hidden_channels[:-1], kernel_sizes[:-1], pooling):
        blocks.append(
            {
                "in_channels": current,
                "hidden_channels": int(output),
                "kernel_size": int(kernel),
                "dropout": float(dropout_probability),
                "pooling": bool(use_pooling),
            }
        )
        current = int(output)
    final = {
        "in_channels": current,
        "hidden_channels": int(hidden_channels[-1]),
        "kernel_size": int(kernel_sizes[-1]),
        "dropout": float(dropout_probability),
    }
    return blocks, final


def build_variant_model_specification(
    variant_path: Path,
    *,
    input_channel_count: int,
    output_class_count: int,
    sequence_length_samples: int,
    dropout_probability: float,
) -> ModelSpecification:
    variant, source_sha256 = load_architecture_variant(variant_path)
    parsed = parameter_model(variant)
    metadata = {
        "variant_name": variant.variant_name,
        "source_path": Path(variant_path).name,
        "source_sha256": source_sha256,
        "is_baseline": variant.is_baseline,
        "reference_variant": variant.reference_variant,
        "changed_factor": variant.changed_factor,
    }

    if isinstance(parsed, (BilstmParameters, BigruParameters)):
        recurrent = _recurrent_blocks(
            input_channel_count,
            list(parsed.hidden_sizes),
            list(parsed.num_layers),
            dropout_probability,
            parsed.bidirectional,
        )
        recurrent_output = int(parsed.hidden_sizes[-1]) * (2 if parsed.bidirectional else 1)
        classifier_input = (
            recurrent_output
            if isinstance(parsed, BilstmParameters) and parsed.pooling
            else int(sequence_length_samples) * recurrent_output
        )
        parameters = {
            "recurrent_blocks": recurrent,
            "classification_blocks": _classification_blocks(
                classifier_input,
                list(parsed.classification_hidden_sizes),
                dropout_probability,
            ),
            "bidirectional": parsed.bidirectional,
        }
        if isinstance(parsed, BilstmParameters):
            parameters["pooling"] = parsed.pooling
        else:
            parameters["output_dropout"] = parsed.output_dropout
    elif isinstance(parsed, CnnParameters):
        blocks, final = _cnn_parameters(
            input_channel_count,
            list(parsed.hidden_channels),
            list(parsed.kernel_sizes),
            list(parsed.pooling),
            dropout_probability,
        )
        parameters = {
            "cnn_blocks": blocks,
            "final_cnn_block": final,
            "classification_blocks": _classification_blocks(
                int(parsed.hidden_channels[-1]),
                list(parsed.classification_hidden_sizes),
                dropout_probability,
            ),
        }
    elif isinstance(parsed, CnnBilstmParameters):
        blocks, final = _cnn_parameters(
            input_channel_count,
            list(parsed.cnn_hidden_channels),
            list(parsed.cnn_kernel_sizes),
            list(parsed.cnn_pooling),
            dropout_probability,
        )
        recurrent = _recurrent_blocks(
            int(parsed.cnn_hidden_channels[-1]),
            list(parsed.recurrent_hidden_sizes),
            list(parsed.recurrent_num_layers),
            dropout_probability,
            parsed.bidirectional,
        )
        recurrent_output = int(parsed.recurrent_hidden_sizes[-1]) * (
            2 if parsed.bidirectional else 1
        )
        if parsed.fusion_method == "concat":
            classifier_input = int(parsed.cnn_hidden_channels[-1]) + recurrent_output
        elif parsed.fusion_method == "lstm":
            classifier_input = recurrent_output
        else:
            classifier_input = 128
        parameters = {
            "cnn_blocks": blocks,
            "final_cnn_block": final,
            "recurrent_blocks": recurrent,
            "classification_blocks": _classification_blocks(
                classifier_input,
                list(parsed.classification_hidden_sizes),
                dropout_probability,
            ),
            "bidirectional": parsed.bidirectional,
            "fusion_method": parsed.fusion_method,
            "output_dropout": parsed.output_dropout,
        }
    else:
        parameters = {
            "transformer_block": {
                "input_size": int(input_channel_count),
                "input_hidden_size": int(parsed.embedding_size),
                "hidden_size": int(parsed.feedforward_size),
                "num_heads": int(parsed.num_heads),
                "num_layers": int(parsed.num_layers),
                "dropout": float(dropout_probability),
            },
            "classification_blocks": _classification_blocks(
                int(parsed.embedding_size),
                list(parsed.classification_hidden_sizes),
                dropout_probability,
            ),
        }
    parameters["_variant"] = metadata
    return ModelSpecification(
        architecture_name=variant.architecture,
        input_channel_count=input_channel_count,
        output_class_count=output_class_count,
        sequence_length_samples=sequence_length_samples,
        architecture_parameters=parameters,
    )
