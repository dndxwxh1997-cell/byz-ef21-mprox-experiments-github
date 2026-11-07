"""Isolated EF21 removal: upload Top-k(STORM), with no residual accumulation.

The original main experiment and all existing component implementations remain
untouched.  This learner reuses their initialization batches, STORM helper,
Top-k operator, proximal server dispatch, robust aggregator and attack routine.
Only the EF21 communication state protocol is removed.

The initial estimator is the same minibatch gradient v_i^0 as in the full
method, but the initial server message is TopK(v_i^0), rather than the full
gradient.  Initialization is not attacked, matching the existing attack start.
Subsequent messages are TopK(v_i^{t+1}) and replace the server's last message.
"""

import torch

from framework.federated.ByzEF21MProx import (
    compress,
    update_momentum_estimate,
    vec_to_params,
)
from framework.federated.instrumented_component_ablation import InstrumentedComponentAblation


NO_EF21_PROTOCOL = {
    "variant": "no_ef21",
    "ef21_enabled": False,
    "estimator_formula": "v_new = grad_next + (1-beta) * (v_old - grad_old)",
    "estimator_gradient_pair": "old and next model on the same minibatch",
    "compression_input": "v_new",
    "upload_formula": "c_i = TopK(v_i), with unscaled retained values",
    "local_g_semantics": "g_vec = c_i, a diagnostic mirror only; not read by the estimator or compressor",
    "server_message_update": "server_g_vec = attacked_c_i; overwrite, never accumulate",
    "initial_estimator": "same normal minibatch v_i^0 as the full method for every client",
    "initial_server_message": "TopK(v_i^0), no initialization attack",
    "initialization_difference_from_full": "only the communicated/mirrored gradient is compressed; model, v0 and minibatch streams are paired",
    "model_step": "same inherited prox_{gamma*lambda*L1}(x - gamma * robust_aggregate(server_messages))",
    "diagnostic_residual": "||TopK(v_i) - v_i||^2/d; direct compression residual, not EF21 tracking",
    "legacy_tracking_fields": "ef21_tracking_* columns alias the direct compression residual for schema compatibility only",
    "legacy_storm_vs_polyak_fields": "retain old (1-beta)*gradient_drift definition; not a comparison against the original SGDM beta convention",
}


class NoEF21Ablation(InstrumentedComponentAblation):
    """Direct compressed STORM messages with the unchanged proximal model step.

    ``variant='no_ef21'`` is public throughout training and logging.  The parent
    validator is mapped to its full-method branch only during construction, so
    the existing original branches do not need to accept any new variant name.
    """

    def __init__(self, *args, **kwargs):
        # An explicit keyword configuration avoids ambiguous positional mapping
        # across the inherited constructors and matches the standalone runners.
        supplied = kwargs.get("config")
        if supplied is None:
            raise ValueError("NoEF21Ablation requires an explicit keyword config")
        config = dict(supplied)
        if config.get("variant", "no_ef21") != "no_ef21":
            raise ValueError("NoEF21Ablation only implements variant='no_ef21'")
        config["variant"] = "full"
        config["no_ef21_protocol"] = dict(NO_EF21_PROTOCOL)
        kwargs["config"] = config
        super().__init__(*args, **kwargs)
        self.variant = "no_ef21"
        self.config["variant"] = "no_ef21"
        self.ef21_enabled = False
        self.compressor_metadata.update({
            "compression_input": "v_new",
            "ef21_enabled": False,
            "server_state_update": "overwrite_with_attacked_message",
        })

    def global_init(self):
        # This consumes exactly the same initialization batches as the parent.
        super().global_init()
        with torch.no_grad():
            for client in self.client_config_list:
                message = compress(
                    client["v_vec"], method="topk",
                    ratio=float(self.config["compress_ratio"]),
                ).detach().clone()
                client["g_vec"] = message.clone()
                client["server_g_vec"] = message.clone()
                client["c_vec"] = message.clone()

    def client_update(self, i, t):
        client = self.client_config_list[i]
        message = client["queue"].get()
        assert message["type"] == "active"
        model = client["model"]
        model.to(self.device)
        batch = self._next_batch(i)
        v_old = client["v_vec"]
        gradients = []

        vec_to_params(model, message["x_t"])
        grad_old, _ = self._stoch_grad(model, batch)
        gradients.append(grad_old)
        vec_to_params(model, message["x_next"])
        grad_next, loss_next = self._stoch_grad(model, batch)
        gradients.append(grad_next)
        v_new = update_momentum_estimate(
            v_old, grad_next, float(self.config["beta"]),
            momentum_type="storm", grad_old=grad_old,
        )
        # Deliberately no read of g_vec and no EF21 difference or accumulation.
        compressed = compress(
            v_new, method="topk", ratio=float(self.config["compress_ratio"]),
        )
        client["v_vec"] = v_new.detach().clone()
        client["c_vec"] = compressed.detach().clone()
        client["g_vec"] = compressed.detach().clone()
        self.record_data["epoch_train_loss"][t] += loss_next / self.client_num

        if i >= int(self.config.get("attack_num", 0)):
            # The parent observer uses delta=v_new-g_old.  Passing zero makes
            # its measured compression input exactly this variant's v_new.
            self._observe_client(i, t, torch.zeros_like(v_old), v_old, gradients)

    @torch.no_grad()
    def _observe_client(self, i, t, g_old, v_old, gradients):
        super()._observe_client(i, t, torch.zeros_like(v_old), v_old, gradients)
        observation = self._diagnostic_clients[-1]
        observation.update({
            "ef21_enabled": False,
            "compression_input_kind": "storm_estimate",
            "direct_compression_residual_squared_norm": observation["ef21_tracking_squared_norm"],
            "direct_compression_residual_mse_per_coordinate": observation["ef21_tracking_mse_per_coordinate"],
        })

    @torch.no_grad()
    def server_aggregate(self, t):
        server_model = self.server_config["model"]
        server_model.to(self.device)
        vec_to_params(server_model, self.server_config["x_next"])
        received = [self.server_config["queue"].get() for _ in range(self.client_num)]
        # Reuse the original attack and its strength on uploaded messages.
        self._apply_attack(received, "c_vec")
        for package in received:
            self.client_config_list[package["index"]]["server_g_vec"] = (
                package["c_vec"].detach().clone()
            )

    def round_compression_diagnostics(self):
        report = super().round_compression_diagnostics()
        report["no_ef21_protocol"] = dict(NO_EF21_PROTOCOL)
        definitions = report["definitions"]
        definitions.update({
            "delta": "v_i^(t+1), the direct STORM estimate before Top-k; no EF21 subtraction",
            "ef21_tracking_squared_norm": "legacy alias: ||TopK(v_i)-v_i||_2^2; direct compression residual, not EF21 tracking",
            "ef21_tracking_mse_per_coordinate": "legacy alias: ||TopK(v_i)-v_i||_2^2/d; direct compression residual, not EF21 tracking",
            "direct_compression_residual_squared_norm": "||TopK(v_i)-v_i||_2^2 before attack",
            "direct_compression_residual_mse_per_coordinate": "||TopK(v_i)-v_i||_2^2/d before attack",
        })
        aggregate = report["aggregate"]
        aggregate["direct_compression_residual_squared_norm_mean"] = aggregate["ef21_tracking_squared_norm_mean"]
        aggregate["direct_compression_residual_mse_per_coordinate_mean"] = aggregate["ef21_tracking_mse_per_coordinate_mean"]
        return report
