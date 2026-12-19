"""Extensible model creation separated from optimization and training."""

from typing import Callable, Dict

from torch import nn

from .academic_architectures import (
    build_historical_bigru,
    build_historical_cnn,
    build_historical_cnn_bilstm,
    build_historical_transformer,
)
from .historical_bilstm import build_historical_bilstm
from .specifications import ModelSpecification

ModelBuilder = Callable[[ModelSpecification], nn.Module]


class UnknownArchitectureError(ValueError):
    pass


class ModelFactory:
    """Name-to-builder registry with explicit duplicate protection."""

    def __init__(self) -> None:
        self._builders: Dict[str, ModelBuilder] = {}

    def register(self, architecture_name: str, builder: ModelBuilder) -> None:
        canonical_name = architecture_name.strip().lower()
        if not canonical_name:
            raise ValueError("architecture_name cannot be empty")
        if canonical_name in self._builders:
            raise ValueError("Architecture is already registered: {}".format(canonical_name))
        self._builders[canonical_name] = builder

    def create(self, specification: ModelSpecification) -> nn.Module:
        canonical_name = specification.architecture_name.lower()
        try:
            builder = self._builders[canonical_name]
        except KeyError as error:
            raise UnknownArchitectureError(
                "Unknown architecture {!r}; registered={}".format(
                    canonical_name, sorted(self._builders)
                )
            ) from error
        model = builder(specification)
        if not isinstance(model, nn.Module):
            raise TypeError("Model builders must return torch.nn.Module")
        return model

    @property
    def registered_architectures(self):
        return tuple(sorted(self._builders))


def _build_custom_lstm(specification: ModelSpecification) -> nn.Module:
    parameters = specification.architecture_parameters
    recurrent_blocks = parameters["recurrent_blocks"]
    classification_blocks = parameters["classification_blocks"]
    bidirectional = bool(parameters.get("bidirectional", True))
    pooling = bool(parameters.get("pooling", True))
    return build_historical_bilstm(
        recurrent_blocks,
        classification_blocks,
        class_count=specification.output_class_count,
        bidirectional=bidirectional,
        pooling=pooling,
    )


def _build_custom_cnn(specification: ModelSpecification) -> nn.Module:
    parameters = specification.architecture_parameters
    return build_historical_cnn(
        parameters["cnn_blocks"],
        parameters["final_cnn_block"],
        parameters["classification_blocks"],
        class_count=specification.output_class_count,
    )


def _build_custom_gru(specification: ModelSpecification) -> nn.Module:
    parameters = specification.architecture_parameters
    return build_historical_bigru(
        parameters["recurrent_blocks"],
        parameters["classification_blocks"],
        class_count=specification.output_class_count,
        bidirectional=bool(parameters.get("bidirectional", True)),
        output_dropout=float(parameters.get("output_dropout", 0.2)),
    )


def _build_cnn_lstm(specification: ModelSpecification) -> nn.Module:
    parameters = specification.architecture_parameters
    return build_historical_cnn_bilstm(
        parameters["cnn_blocks"],
        parameters["final_cnn_block"],
        parameters["recurrent_blocks"],
        parameters["classification_blocks"],
        class_count=specification.output_class_count,
        bidirectional=bool(parameters.get("bidirectional", True)),
        fusion_method=str(parameters.get("fusion_method", "concat")),
        output_dropout=float(parameters.get("output_dropout", 0.5)),
    )


def _build_transformer(specification: ModelSpecification) -> nn.Module:
    parameters = specification.architecture_parameters
    return build_historical_transformer(
        parameters["transformer_block"],
        parameters["classification_blocks"],
        class_count=specification.output_class_count,
    )


def create_default_model_factory() -> ModelFactory:
    factory = ModelFactory()
    factory.register("custom_bilstm", _build_custom_lstm)
    factory.register("customlstm", _build_custom_lstm)
    factory.register("custom_cnn", _build_custom_cnn)
    factory.register("customcnn", _build_custom_cnn)
    factory.register("custom_bigru", _build_custom_gru)
    factory.register("customgru", _build_custom_gru)
    factory.register("cnn_bilstm", _build_cnn_lstm)
    factory.register("cnn_lstm", _build_cnn_lstm)
    factory.register("cnn-lstm", _build_cnn_lstm)
    factory.register("transformer_encoder", _build_transformer)
    factory.register("transformer", _build_transformer)
    return factory
