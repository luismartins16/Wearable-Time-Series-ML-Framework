"""Temporal Grad-CAM for convolutional sequence backbones."""

import torch
import torch.nn.functional as functional
from torch import nn


def resolve_gradcam_layer(model: nn.Module) -> nn.Conv1d:
    """Return the architecture-declared layer or the final Conv1d fallback."""

    candidates = []
    for module in model.modules():
        resolver = getattr(module, "gradcam_target_layer", None)
        if callable(resolver):
            layer = resolver()
            if not isinstance(layer, nn.Conv1d):
                raise TypeError("gradcam_target_layer() must return Conv1d")
            return layer
        if isinstance(module, nn.Conv1d):
            candidates.append(module)
    if not candidates:
        raise ValueError(
            "Grad-CAM requires a convolutional architecture with at least one Conv1d layer"
        )
    return candidates[-1]


def compute_gradcam_1d(model, inputs, targets, target_layer):
    activations = []
    gradients = []

    def capture(_module, _module_inputs, output):
        activations.append(output)
        output.register_hook(lambda gradient: gradients.append(gradient))

    handle = target_layer.register_forward_hook(capture)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(inputs)
        logits.gather(1, targets.reshape(-1, 1)).sum().backward()
    finally:
        handle.remove()
    if len(activations) != 1 or len(gradients) != 1:
        raise RuntimeError("Grad-CAM hook did not capture exactly one activation/gradient pair")
    activation = activations[0]
    gradient = gradients[0]
    weights = gradient.mean(dim=2, keepdim=True)
    contributions = weights * activation
    cam = torch.relu(contributions.sum(dim=1))
    cam = functional.interpolate(
        cam.unsqueeze(1), size=inputs.shape[1], mode="linear", align_corners=False
    ).squeeze(1)
    maxima = cam.amax(dim=1, keepdim=True)
    cam = torch.where(maxima > 0, cam / maxima.clamp_min(1.0e-12), torch.zeros_like(cam))
    return cam, contributions
