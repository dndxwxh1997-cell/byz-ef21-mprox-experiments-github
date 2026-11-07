"""Observe component mechanisms without changing any training update or RNG.

All measurements refer to honest clients, whose indices are ``attack_num`` to
``client_num - 1`` in the inherited experiment.  This class wraps the existing
client update; it neither copies the algorithm nor evaluates additional gradients.
"""

import copy
import math

import torch

from framework.federated.component_ablation import ComponentAblation


DIAGNOSTIC_DEFINITIONS = {
    "delta": "v_i^(t+1) - g_i^t before compression",
    "compression_error_squared_norm": "||c_i^(t+1) - delta_i^(t+1)||_2^2",
    "compression_error_ratio": "||c_i^(t+1) - delta_i^(t+1)||_2^2 / ||delta_i^(t+1)||_2^2; null when delta=0",
    "compression_error_ratio_mean": "arithmetic mean of defined per-client ratios; zero-denominator clients are excluded",
    "compression_error_ratio_micro": "sum_i ||c_i-delta_i||_2^2 / sum_i ||delta_i||_2^2; null when all deltas=0",
    "ef21_tracking_squared_norm": "||g_i^(t+1) - v_i^(t+1)||_2^2, after the local EF21 update",
    "ef21_tracking_mse_per_coordinate": "||g_i^(t+1) - v_i^(t+1)||_2^2 / d; not estimator error against an exact gradient",
    "storm_correction": "(1-beta) * (v_i^t - grad_batch(x^t)); null for Polyak",
    "gradient_drift": "grad_batch(x^(t+1)) - grad_batch(x^t) on the same batch; null for Polyak",
    "storm_vs_polyak_delta": "(1-beta) * gradient_drift, the STORM minus Polyak estimator for identical incoming states; null for Polyak",
    "momentum_increment": "v_i^(t+1) - v_i^t",
    "actual_nonzeros": "number of nonzero values in c_i; may be smaller than the selected coordinate budget if delta contains zeros",
}


def _squared_norm(vector):
    # Accumulate diagnostics in float64, without changing training tensor dtype.
    value = vector.detach().to(dtype=torch.float64).square().sum().item()
    if not math.isfinite(value):
        raise RuntimeError("Non-finite component diagnostic encountered")
    return value


def _mean(values):
    defined = [value for value in values if value is not None]
    return sum(defined) / len(defined) if defined else None


class InstrumentedComponentAblation(ComponentAblation):
    """Add per-round honest-client compression and STORM diagnostics.

    The runner calls ``start_round_diagnostics(t)`` immediately before dispatch,
    executes the ordinary inherited round, then calls
    ``round_compression_diagnostics()``.  Exact local-gradient estimation error
    and model sparsity are deliberately left to the runner's milestone evaluator.
    """

    def __init__(self, *args, **kwargs):
        # Parent initialization itself calls _stoch_grad.  Do not capture those
        # gradients, and do not require any post-initialization fields yet.
        self._diagnostic_gradient_capture = None
        self._diagnostic_clients = []
        self._diagnostic_round = None
        super().__init__(*args, **kwargs)

    def start_round_diagnostics(self, round_index=None):
        """Clear observations; consumes neither a batch nor random numbers."""
        self._diagnostic_clients = []
        self._diagnostic_round = round_index

    def _stoch_grad(self, model, batch):
        gradient, loss = super()._stoch_grad(model, batch)
        if self._diagnostic_gradient_capture is not None:
            self._diagnostic_gradient_capture.append(gradient.detach().clone())
        return gradient, loss

    def client_update(self, i, t):
        if i < int(self.config.get("attack_num", 0)):
            return super().client_update(i, t)

        client = self.client_config_list[i]
        g_old = client["g_vec"].detach().clone()
        v_old = client["v_vec"].detach().clone()
        gradients = []
        self._diagnostic_gradient_capture = gradients
        try:
            result = super().client_update(i, t)
        finally:
            self._diagnostic_gradient_capture = None
        self._observe_client(i, t, g_old, v_old, gradients)
        return result

    @torch.no_grad()
    def _observe_client(self, i, t, g_old, v_old, gradients):
        client = self.client_config_list[i]
        v_new, g_new, compressed = client["v_vec"], client["g_vec"], client["c_vec"]
        delta = v_new - g_old
        delta_squared = _squared_norm(delta)
        compression_error_squared = _squared_norm(compressed - delta)
        tracking_squared = _squared_norm(g_new - v_new)
        dimension = delta.numel()
        observation = {
            "round": int(t),
            "client_index": int(i),
            "dimension": dimension,
            "selected_coordinate_budget": self.compressor_metadata["k"],
            "actual_nonzeros": int(torch.count_nonzero(compressed).item()),
            "gradient_evaluations_observed": len(gradients),
            "delta_squared_norm": delta_squared,
            "compressed_squared_norm": _squared_norm(compressed),
            "compression_error_squared_norm": compression_error_squared,
            "compression_error_ratio": (
                compression_error_squared / delta_squared if delta_squared > 0.0 else None
            ),
            "ef21_tracking_squared_norm": tracking_squared,
            "ef21_tracking_norm": math.sqrt(tracking_squared),
            "ef21_tracking_mse_per_coordinate": tracking_squared / dimension,
            "momentum_increment_squared_norm": _squared_norm(v_new - v_old),
            "storm_correction_squared_norm": None,
            "storm_correction_norm": None,
            "gradient_drift_squared_norm": None,
            "gradient_drift_norm": None,
            "storm_vs_polyak_delta_squared_norm": None,
            "storm_vs_polyak_delta_norm": None,
        }
        if self.momentum_type == "storm":
            if len(gradients) != 2:
                raise RuntimeError("STORM diagnostics require its two existing gradient evaluations")
            beta = float(self.config["beta"])
            correction_squared = _squared_norm((1.0 - beta) * (v_old - gradients[0]))
            gradient_drift_squared = _squared_norm(gradients[1] - gradients[0])
            estimator_delta_squared = _squared_norm((1.0 - beta) * (gradients[1] - gradients[0]))
            observation.update({
                "storm_correction_squared_norm": correction_squared,
                "storm_correction_norm": math.sqrt(correction_squared),
                "gradient_drift_squared_norm": gradient_drift_squared,
                "gradient_drift_norm": math.sqrt(gradient_drift_squared),
                "storm_vs_polyak_delta_squared_norm": estimator_delta_squared,
                "storm_vs_polyak_delta_norm": math.sqrt(estimator_delta_squared),
            })
        elif len(gradients) != 1:
            raise RuntimeError("Polyak diagnostics require its one existing gradient evaluation")
        if self._diagnostic_round is None:
            self._diagnostic_round = int(t)
        self._diagnostic_clients.append(observation)

    def round_compression_diagnostics(self):
        """Return JSON-ready per-client observations and unambiguous averages.

        Mean ratios weight clients equally; the micro ratio weights them by their
        pre-compression squared delta norm.  Neither metric is a standard error.
        EF21 MSE averages each client's squared residual divided by dimension.
        """
        clients = self._diagnostic_clients
        delta_squared = sum(item["delta_squared_norm"] for item in clients)
        compression_squared = sum(item["compression_error_squared_norm"] for item in clients)
        mean_fields = (
            "delta_squared_norm", "compressed_squared_norm", "compression_error_squared_norm",
            "ef21_tracking_squared_norm", "ef21_tracking_norm", "ef21_tracking_mse_per_coordinate",
            "momentum_increment_squared_norm", "storm_correction_squared_norm", "storm_correction_norm",
            "gradient_drift_squared_norm", "gradient_drift_norm",
            "storm_vs_polyak_delta_squared_norm", "storm_vs_polyak_delta_norm", "actual_nonzeros",
        )
        aggregate = {
            "n_clients": len(clients),
            "n_defined_compression_ratios": sum(item["compression_error_ratio"] is not None for item in clients),
            "n_zero_delta_clients": sum(item["delta_squared_norm"] == 0.0 for item in clients),
            "compression_error_ratio_mean": _mean([item["compression_error_ratio"] for item in clients]),
            "compression_error_ratio_micro": compression_squared / delta_squared if delta_squared > 0.0 else None,
            "delta_squared_norm_sum": delta_squared,
            "compression_error_squared_norm_sum": compression_squared,
        }
        aggregate.update({name + "_mean": _mean([item[name] for item in clients]) for name in mean_fields})
        return {
            "round": self._diagnostic_round,
            "definitions": dict(DIAGNOSTIC_DEFINITIONS),
            "clients": copy.deepcopy(clients),
            "aggregate": aggregate,
        }
