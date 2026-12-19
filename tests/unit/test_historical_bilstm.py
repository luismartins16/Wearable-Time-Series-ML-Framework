"""Regression checks for the self-contained historical BiLSTM."""

import torch

from wearable_ml.models import (
    create_default_model_factory,
    historical_bilstm_specification,
)


def test_historical_bilstm_parameter_contract_and_output_shape():
    specification = historical_bilstm_specification(sequence_length_samples=100)
    model = create_default_model_factory().create(specification)
    state_names = set(model.state_dict())

    assert "0.blocks.0.weight_ih_l0" in state_names
    assert "0.blocks.3.weight_ih_l0" in state_names
    assert "1.layers.fc0.weight" in state_names
    assert "1.classifier.weight" in state_names
    assert sum(parameter.numel() for parameter in model.parameters()) == 351816
    output = model(torch.zeros(2, 100, 8))
    assert output.shape == (2, 8)


def test_window_length_does_not_change_pooled_model_parameterization():
    first = create_default_model_factory().create(
        historical_bilstm_specification(sequence_length_samples=100)
    )
    second = create_default_model_factory().create(
        historical_bilstm_specification(sequence_length_samples=200)
    )

    assert list(first.state_dict()) == list(second.state_dict())
    assert sum(item.numel() for item in first.parameters()) == sum(
        item.numel() for item in second.parameters()
    )
