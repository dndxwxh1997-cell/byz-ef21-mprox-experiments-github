"""Original-SGDM Polyak convention for an isolated component rerun.

The existing component ablations and their saved results are unchanged.  This
adapter changes only the Polyak client's estimator, by calling the original
ByzEF21_SGDM.client_update implementation directly.  Its server dispatch,
initialization, EF21 state, Top-k, proximal update and attack are inherited from
the component experiment, rather than copied from the SGDM baseline.
"""

from contextlib import contextmanager
import threading

from framework.federated.ByzEF21_SGDM import ByzEF21_SGDM
from framework.federated.instrumented_component_ablation import InstrumentedComponentAblation


POLYAK_CONVENTION = {
    "name": "original_Byz_EF21_SGDM",
    "formula": "v_new = beta * v_old + (1 - beta) * grad_next",
    "beta_meaning": "retained_old_momentum_weight",
    "source": "framework/federated/ByzEF21_SGDM.py::ByzEF21_SGDM.client_update",
}


class OriginalSGDMPolyakAblation(InstrumentedComponentAblation):
    """Keep every inherited component, replacing only Polyak's client update.

    The inherited ``momentum_type='heavy_ball'`` label selects one gradient
    evaluation for instrumentation.  It does not execute the old heavy-ball
    helper in the Polyak branch: the original SGDM method below uses beta as
    the retained momentum weight.  Config beta is never complemented.
    """

    def client_update(self, i, t):
        if self.variant != "polyak":
            return super().client_update(i, t)

        if i < int(self.config.get("attack_num", 0)):
            return ByzEF21_SGDM.client_update(self, i, t)

        client = self.client_config_list[i]
        g_old = client["g_vec"].detach().clone()
        v_old = client["v_vec"].detach().clone()
        gradients = []
        self._diagnostic_gradient_capture = gradients
        try:
            result = ByzEF21_SGDM.client_update(self, i, t)
        finally:
            self._diagnostic_gradient_capture = None
        self._observe_client(i, t, g_old, v_old, gradients)
        return result

    def round_compression_diagnostics(self):
        report = super().round_compression_diagnostics()
        if self.variant == "polyak":
            report["polyak_convention"] = dict(
                POLYAK_CONVENTION,
                beta=float(self.config["beta"]),
                retained_momentum_weight=float(self.config["beta"]),
                fresh_gradient_weight=1.0 - float(self.config["beta"]),
            )
        # Existing STORM-minus-Polyak fields retain their legacy definition
        # (fresh-gradient beta convention) for compatibility.  They are null
        # for this Polyak branch and must not be interpreted as a comparison
        # with the original-SGDM convention.
        return report


_RUN_ONE_LOCK = threading.RLock()


@contextmanager
def use_original_sgdm_polyak():
    """Scoped in-process injection for the unchanged shared logging runner.

    The old runner imports its learner inside ``run_one``.  Substituting that
    symbol within this serial context lets us reuse its entire measurement and
    checkpoint loop without editing an existing source file.  Finally restores
    the original symbol even if training raises.  All callers in a process must
    use this context; this is intended for the sequential standalone runner.
    """
    import framework.federated.instrumented_component_ablation as shared

    with _RUN_ONE_LOCK:
        previous = shared.InstrumentedComponentAblation
        shared.InstrumentedComponentAblation = OriginalSGDMPolyakAblation
        try:
            yield
        finally:
            shared.InstrumentedComponentAblation = previous


def run_one_sgdm_polyak(*args, **kwargs):
    """Run unchanged measurements with the original-SGDM estimator injected."""
    from train_component_pilot import run_one

    with use_original_sgdm_polyak():
        result = run_one(*args, **kwargs)
    if result.get("variant") == "polyak":
        beta = float(result["setting"]["beta"])
        result["momentum_convention"] = dict(
            POLYAK_CONVENTION,
            beta=beta,
            retained_momentum_weight=beta,
            fresh_gradient_weight=1.0 - beta,
        )
    return result
