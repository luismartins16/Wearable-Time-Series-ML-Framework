"""Typed YAML recipes. Paths in a recipe are relative to the YAML file."""

from itertools import product
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

Model = Literal["custom_cnn", "custom_bilstm", "custom_bigru", "cnn_bilstm", "transformer_encoder"]
Name = Annotated[str, Field(min_length=1, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*$")]
Ratio = Annotated[float, Field(ge=0, lt=1)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Source(Strict):
    format: Literal["csv", "npz", "uci_har"]
    path: Path
    hz: PositiveFloat
    sensors: dict[Name, list[str]] = Field(min_length=1)
    classes: list[str] = Field(min_length=2)
    magnitudes: list[Name] = []
    # Optional mapping from canonical names to the input CSV headings.
    columns: dict[Literal["subject", "trial", "label", "sample", "site", "split"], str] = {}
    label_map: dict[str, str] = {}
    lowpass_hz: PositiveFloat | None = None
    filter_order: int = Field(default=4, ge=1, le=10)
    excluded_labels: list[str] = []

    @property
    def axes(self):
        return [col for cols in self.sensors.values() for col in cols]

    @model_validator(mode="after")
    def check_schema(self):
        if any(not cols for cols in self.sensors.values()):
            raise ValueError("Empty sensor group")
        for items in (self.classes, self.axes, self.magnitudes, self.columns.values()):
            if any(not v.strip() for v in items) or len(items) != len(set(items)):
                raise ValueError("Duplicate or blank name in data schema")
        if not set(self.magnitudes) <= self.sensors.keys():
            raise ValueError("Unknown group in magnitudes")
        metadata = {"subject", "trial", "sample", "site", "label", "split"}
        if len({self.columns.get(k, k) for k in metadata}) != len(metadata):
            raise ValueError("CSV column mappings must be unique")
        if set(self.axes) & (
            metadata
            | {g + "_norm" for g in self.magnitudes}
            | {
                self.columns.get(k, k)
                for k in ("subject", "trial", "sample", "site", "label", "split")
            }
        ):
            raise ValueError("Sensor names must be distinct from metadata and derived channels")
        if set(self.label_map.values()) - set(self.classes):
            raise ValueError("label_map refers to unknown classes")
        if self.lowpass_hz and self.lowpass_hz >= self.hz / 2:
            raise ValueError("Low-pass cutoff must be below Nyquist")
        if self.format == "uci_har" and (self.hz != 50 or self.lowpass_hz or self.excluded_labels):
            raise ValueError("Use the original preprocessed UCI HAR windows at 50 Hz")
        return self


class Validation(Strict):
    method: Literal["grouped", "loso", "loio"] = "grouped"
    folds: int = Field(default=3, ge=2)
    holdout_subjects: list[str] = []
    holdout_sites: list[str] = []
    holdout_fraction: Ratio = 0

    @model_validator(mode="after")
    def one_source(self):
        if sum(map(bool, (self.holdout_subjects, self.holdout_sites, self.holdout_fraction))) > 1:
            raise ValueError("Choose only one holdout policy")
        return self


class Grid(Strict):
    architecture: list[Model] = ["custom_cnn"]
    window: list[Annotated[int, Field(ge=4)]] = [64]
    stride: list[PositiveInt] | None = None
    overlap: list[Ratio] | None = None
    batch: list[Annotated[int, Field(ge=2)]] = [32]
    lr: list[PositiveFloat] = [0.001]
    dropout: list[Ratio] = [0.2]
    weight_decay: list[Annotated[float, Field(ge=0)]] = [0.01]
    normalization: list[Literal["standard", "minmax", "none"]] = ["standard"]
    balance: list[Literal["none", "weighted"]] = ["none"]

    def candidates(self):
        if self.stride and self.overlap:
            raise ValueError("Specify stride or overlap, not both")
        fields = self.model_dump(exclude_none=True)
        for key, values in fields.items():
            if not values or len(set(values)) != len(values):
                raise ValueError(f"Empty or repeated grid values in {key}")
        seen = set()
        for row in product(*fields.values()):
            p = dict(zip(fields, row))
            if "stride" not in p:
                p["stride"] = max(1, round(p["window"] * (1 - p.pop("overlap", 0.5))))
            if p["stride"] > p["window"]:
                raise ValueError("Stride cannot exceed window length")
            identifier = tuple(sorted(p.items()))
            if identifier in seen:
                raise ValueError("Rounded overlap duplicates another grid candidate")
            seen.add(identifier)
            yield p


class Recipe(Strict):
    data: Source
    validation: Validation = Validation()
    grid: Grid = Grid()
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    epochs: PositiveInt = 10
    patience: PositiveInt = 3
    scheduler_step: PositiveInt | None = None
    scheduler_gamma: PositiveFloat = 0.5
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    threads: PositiveInt = 1
    label_policy: Literal["majority", "center", "strict_pure"] = "majority"
    min_purity: float = Field(default=0, ge=0, le=1)
    bootstrap: int = Field(default=1000, ge=10)
    variants: dict[Model, Path] = {}
    ablations: dict[Name, list[Name]] = {}

    @model_validator(mode="after")
    def validate_experiment(self):
        if any(
            not groups
            or len(set(groups)) != len(groups)
            or not set(groups) <= self.data.sensors.keys()
            for groups in self.ablations.values()
        ):
            raise ValueError("Invalid sensor subset")
        if self.data.format == "uci_har" and (
            self.grid.window != [128] or self.grid.stride != [128]
        ):
            raise ValueError("UCI HAR requires window [128] and stride [128] for existing windows")
        for _ in self.grid.candidates():
            pass
        names = [s.casefold() for s in self.ablations]
        if len(names) != len(set(names)) or "all_sensors" in names:
            raise ValueError("Choose distinct case names and reserve all_sensors")
        return self


def load(path):
    path = Path(path).resolve()
    cfg = Recipe.model_validate(yaml.safe_load(path.read_text(encoding="utf-8-sig")))
    cfg.data.path = (path.parent / cfg.data.path).resolve()
    cfg.variants = {k: (path.parent / v).resolve() for k, v in cfg.variants.items()}
    return cfg
