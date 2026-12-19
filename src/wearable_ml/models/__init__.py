"""Model specifications and isolated construction."""

from .factory import ModelFactory, UnknownArchitectureError, create_default_model_factory
from .specifications import (
    ACADEMIC_ARCHITECTURE_ALIASES,
    ModelSpecification,
    academic_har_model_specification,
    historical_bilstm_specification,
)
from .variants import (
    BASELINE_VARIANTS,
    ArchitectureVariant,
    build_variant_model_specification,
    load_architecture_variant,
    resolve_variant_path,
)

__all__ = [
    "ModelFactory",
    "ModelSpecification",
    "ACADEMIC_ARCHITECTURE_ALIASES",
    "UnknownArchitectureError",
    "academic_har_model_specification",
    "create_default_model_factory",
    "historical_bilstm_specification",
    "ArchitectureVariant",
    "BASELINE_VARIANTS",
    "build_variant_model_specification",
    "load_architecture_variant",
    "resolve_variant_path",
]
