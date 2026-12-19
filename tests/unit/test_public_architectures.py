"""Check the real baseline variants at each window length on synthetic CPU input."""

from pathlib import Path

import pytest
import torch

from wearable_ml.models import (
    build_variant_model_specification,
    create_default_model_factory,
    resolve_variant_path,
)


@pytest.mark.parametrize(
    "architecture",
    ["custom_cnn", "custom_bilstm", "custom_bigru", "cnn_bilstm", "transformer_encoder"],
)
@pytest.mark.parametrize("length", [50, 100, 150])
def test_baseline_forward_backward(architecture, length):
    directory = Path(__file__).resolve().parents[2] / "configs" / "models" / "variants"
    path = resolve_variant_path(directory, architecture=architecture, variant_name="baseline")
    spec = build_variant_model_specification(
        path,
        input_channel_count=8,
        output_class_count=8,
        sequence_length_samples=length,
        dropout_probability=0.2,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = create_default_model_factory().create(spec)
        logits = model(torch.randn(2, length, 8))
        assert logits.shape == (2, 8)
        assert torch.isfinite(logits).all()
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(grad).all() for grad in gradients)
        assert any(grad.abs().sum() > 0 for grad in gradients)
