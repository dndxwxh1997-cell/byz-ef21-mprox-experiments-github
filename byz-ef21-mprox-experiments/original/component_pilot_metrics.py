"""Read-only mechanism measurements for the independent component pilot.

The full-gradient reference is the mean cross-entropy at each honest client's
entire local dataset. L1 is included only in the proximal-gradient mapping, not
in the smooth-gradient estimator error. Model biases participate in all metrics.
"""

import copy
import math
from numbers import Integral


def parameter_sparsity(model, torch, near_zero_threshold=1e-5):
    """Count exact/near zeros over all model parameters, including biases.

    Near zero means ``abs(parameter) <= near_zero_threshold`` and includes exact
    zeros. No original parameters, gradients, mode or random state are changed.
    """
    threshold = float(near_zero_threshold)
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("near_zero_threshold must be finite and nonnegative")
    parameter_count, exact_count, near_count = 0, 0, 0
    l1_norm, squared_l2_norm = 0.0, 0.0
    with torch.no_grad():
        for parameter in model.parameters():
            values = parameter.detach()
            parameter_count += values.numel()
            exact_count += int((values == 0).sum().item())
            near_count += int((values.abs() <= threshold).sum().item())
            promoted = values.to(dtype=torch.float64)
            l1_norm += promoted.abs().sum().item()
            squared_l2_norm += promoted.square().sum().item()
    if parameter_count == 0:
        raise ValueError("The model has no parameters")
    if not math.isfinite(l1_norm) or not math.isfinite(squared_l2_norm):
        raise RuntimeError("Non-finite model parameters in sparsity measurement")
    return {
        "parameter_count": parameter_count,
        "exact_zero_count": exact_count,
        "exact_zero_fraction": exact_count / parameter_count,
        "near_zero_count": near_count,
        "near_zero_fraction": near_count / parameter_count,
        "near_zero_threshold": threshold,
        "l1_norm": l1_norm,
        "l2_norm": math.sqrt(squared_l2_norm),
    }


def measure_gradient_diagnostics(
    learner, client_data, lam, torch, batch_size=8192, mapping_step=0.01,
):
    """Measure exact honest local CE-gradient error without touching training.

    ``client_data[i] = (features, labels)`` uses the global client index and may
    be a list or dictionary. References are computed on a deep-copied eval-mode
    probe using chunked sum losses divided by that client's sample count. Unequal
    local sizes are therefore supported, while honest clients retain equal weight.

    Returned estimator/tracking MSEs are mean squared errors per coordinate:
    ``mean_H ||v_i-grad CE_i(x)||^2 / d`` and
    ``mean_H ||g_i-v_i||^2 / d``. The proximal-gradient mapping uses the exact
    mean honest smooth gradient and the supplied step/positive L1 coefficient.
    CPU RNG, and the probe device's CUDA RNG when relevant, are restored on exit.
    """
    lam, mapping_step = float(lam), float(mapping_step)
    if not math.isfinite(lam) or lam < 0:
        raise ValueError("lam must be finite and nonnegative")
    if not math.isfinite(mapping_step) or mapping_step <= 0:
        raise ValueError("mapping_step must be positive and finite")
    if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    model = learner.server_config["model"]
    parameters = list(model.parameters())
    if not parameters:
        raise ValueError("The model has no parameters")
    dimension = sum(parameter.numel() for parameter in parameters)
    device = parameters[0].device
    first_honest = int(learner.config.get("attack_num", 0))
    honest_indices = list(range(first_honest, int(learner.client_num)))
    if not honest_indices:
        raise ValueError("At least one honest client is required")
    cuda_devices = []
    if device.type == "cuda":
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()]

    with torch.random.fork_rng(devices=cuda_devices, enabled=True):
        probe = copy.deepcopy(model).eval()
        probe_parameters = list(probe.parameters())
        true_gradient_sum = torch.zeros(dimension, dtype=torch.float64, device=device)
        estimator_squared_sum, tracking_squared_sum = 0.0, 0.0
        clients = []
        with torch.enable_grad():
            for index in honest_indices:
                features, labels = client_data[index]
                if not isinstance(features, torch.Tensor) or not isinstance(labels, torch.Tensor):
                    raise TypeError("Each client_data value must contain feature and label tensors")
                count = len(labels)
                if count == 0 or len(features) != count:
                    raise ValueError("Each honest client needs equal, nonempty feature/label lengths")
                probe.zero_grad(set_to_none=True)
                for start in range(0, count, int(batch_size)):
                    stop = start + int(batch_size)
                    output = probe(features[start:stop].to(device))
                    loss = torch.nn.functional.cross_entropy(
                        output, labels[start:stop].to(device), reduction="sum",
                    ) / count
                    loss.backward()
                gradient = torch.cat([
                    torch.zeros_like(parameter).reshape(-1) if parameter.grad is None
                    else parameter.grad.detach().reshape(-1)
                    for parameter in probe_parameters
                ]).to(dtype=torch.float64)
                true_gradient_sum += gradient
                client = learner.client_config_list[index]
                estimate = client["v_vec"].detach().to(device=device, dtype=torch.float64)
                tracked = client["g_vec"].detach().to(device=device, dtype=torch.float64)
                if estimate.numel() != dimension or tracked.numel() != dimension:
                    raise ValueError("Client state dimension does not match the model")
                estimator_squared = (estimate - gradient).square().sum().item()
                tracking_squared = (tracked - estimate).square().sum().item()
                estimator_squared_sum += estimator_squared
                tracking_squared_sum += tracking_squared
                clients.append({
                    "client_index": index, "sample_count": count,
                    "estimator_squared_norm": estimator_squared,
                    "estimator_mse": estimator_squared / dimension,
                    "tracking_squared_norm": tracking_squared,
                    "tracking_mse": tracking_squared / dimension,
                    "true_grad_norm": gradient.square().sum().sqrt().item(),
                })

        with torch.no_grad():
            mean_gradient = true_gradient_sum / len(honest_indices)
            parameter_vector = torch.cat([parameter.detach().reshape(-1) for parameter in parameters]).to(dtype=torch.float64)
            before_prox = parameter_vector - mapping_step * mean_gradient
            after_prox = before_prox.sign() * (before_prox.abs() - mapping_step * lam).clamp_min(0.0)
            mapping = (parameter_vector - after_prox) / mapping_step
            true_grad_mean_sq = mean_gradient.square().sum().item()
            result = {
                "client_count": len(honest_indices),
                "dimension": dimension,
                "estimator_mse": estimator_squared_sum / (len(honest_indices) * dimension),
                "tracking_mse": tracking_squared_sum / (len(honest_indices) * dimension),
                "true_grad_mean_norm": math.sqrt(true_grad_mean_sq),
                "true_grad_mean_sq": true_grad_mean_sq,
                "prox_gradient_mapping_sq": mapping.square().sum().item(),
                "mapping_step": mapping_step,
                "prox_lam": lam,
                "gradient_target": "full_local_empirical_cross_entropy_without_L1",
                "client_weighting": "equal_honest_client_weights",
                "clients": clients,
            }
    for name in ("estimator_mse", "tracking_mse", "true_grad_mean_norm", "prox_gradient_mapping_sq"):
        if not math.isfinite(result[name]):
            raise RuntimeError("Non-finite gradient diagnostic: {}".format(name))
    return result
