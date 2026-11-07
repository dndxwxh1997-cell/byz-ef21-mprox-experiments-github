"""Controlled component changes to the existing Byz-EF21-MPROX implementation.

This module does not change the original training entry points.  The independent
experiment runner supplies the shared data, model, configuration and logging loop.
Only the explicitly selected component differs from the inherited full method.
"""

import math
from numbers import Integral

import torch

from framework.federated.ByzEF21MProx import (
    params_to_vec,
    update_momentum_estimate,
    vec_to_params,
)
from train_comparison import ByzEF21MProx_Ext


VARIANTS = ("full", "polyak", "subgradient", "random_contractive")


def compressor_spec(dimension, ratio, method="topk"):
    """Describe the exact coordinate budget and guaranteed contraction parameter.

    Both methods retain k = max(1, floor(ratio * dimension)) coordinates without
    rescaling their values.  Top-k satisfies the contraction inequality
    deterministically.  Uniform random k-sparsification satisfies it in expectation
    with equality: E ||C(z) - z||^2 = (1 - k/d) ||z||^2.
    """
    if isinstance(dimension, bool) or not isinstance(dimension, Integral) or dimension < 1:
        raise ValueError("dimension must be a positive integer")
    if isinstance(ratio, bool):
        raise ValueError("ratio must be a finite number in (0, 1]")
    ratio = float(ratio)
    if not math.isfinite(ratio) or not 0.0 < ratio <= 1.0:
        raise ValueError("ratio must be a finite number in (0, 1]")
    if method not in ("topk", "random_contractive"):
        raise ValueError("Supported component compressors are topk and random_contractive")
    dimension = int(dimension)
    k = max(1, int(dimension * ratio))
    alpha = k / dimension
    return {
        "method": method,
        "dimension": dimension,
        "requested_ratio": ratio,
        "k": k,
        "actual_ratio": alpha,
        "contraction_alpha": alpha,
        "value_scaling": 1.0,
        "unbiased": False if k < dimension else True,
        "support_rule": (
            "largest_absolute_coordinates" if method == "topk"
            else "uniform_k_subset_without_replacement"
        ),
        "contraction_guarantee": "deterministic" if method == "topk" else "in_expectation",
    }


@torch.no_grad()
def contractive_random_k(v, k, generator):
    r"""Uniform, unscaled random k-sparsifier C(z)_j = z_j 1{j in S}.

    S is drawn uniformly over the k-subsets of {0, ..., d-1}.  In particular,
    there is NO d/k multiplier: E[C(z)] = (k/d) z, so this is the biased
    contractive compressor, rather than the baselines' unbiased Rand-k.
    An explicit generator is mandatory to isolate compression randomness from
    the paired initialization and minibatch streams.
    """
    if not isinstance(v, torch.Tensor) or v.ndim != 1 or v.numel() == 0:
        raise ValueError("v must be a nonempty one-dimensional tensor")
    if isinstance(k, bool) or not isinstance(k, Integral) or not 1 <= k <= v.numel():
        raise ValueError("k must be an integer between 1 and v.numel()")
    if not isinstance(generator, torch.Generator):
        raise ValueError("An explicit torch.Generator is required")
    # torch checks compatibility between the generator device and v.device.
    indices = torch.randperm(v.numel(), device=v.device, generator=generator)[:int(k)]
    out = torch.zeros_like(v)
    out[indices] = v[indices]
    return out


class ComponentAblation(ByzEF21MProx_Ext):
    """Four variants sharing the original initialization and EF21 state protocol.

    ``config['variant']`` selects one of ``VARIANTS``.  Polyak uses the already
    implemented normalized heavy-ball estimator, with beta the fresh-gradient
    weight.  Subgradient keeps the same positive L1 coefficient and substitutes
    only the server model step.  Random contraction substitutes only the
    compressor and uses one dedicated generator per client.
    """

    def __init__(
        self,
        epoch_num,
        client_num,
        client_dataset_list,
        test_dataset,
        model,
        model_save_path=None,
        device=torch.device("cpu"),
        config=None,
    ):
        if config is None:
            raise ValueError("ComponentAblation requires an explicit shared experiment config")
        config = dict(config)
        self.variant = config.get("variant", "full")
        if self.variant not in VARIANTS:
            raise ValueError("Unknown component ablation variant: {}".format(self.variant))

        expected_momentum = "heavy_ball" if self.variant == "polyak" else "storm"
        expected_compressor = (
            "random_contractive" if self.variant == "random_contractive" else "topk"
        )
        for name, expected in (
            ("momentum_type", expected_momentum),
            ("compress_method", expected_compressor),
            ("prox_type", "l1"),
        ):
            supplied = config.get(name, expected)
            if supplied != expected:
                raise ValueError("{}={} conflicts with variant {} (expected {})".format(
                    name, supplied, self.variant, expected))
            config[name] = expected

        lam = float(config.get("prox_lam", 0.0))
        if not math.isfinite(lam) or lam <= 0.0:
            raise ValueError("Every component variant requires the same positive prox_lam")
        dimension = sum(parameter.numel() for parameter in model.parameters())
        self.compressor_metadata = compressor_spec(
            dimension, config.get("compress_ratio", 0.1), expected_compressor,
        )
        config["compress_ratio"] = self.compressor_metadata["requested_ratio"]

        compression_seed = config.get("compression_seed", config.get("data_seed", 0))
        if (isinstance(compression_seed, bool)
                or not isinstance(compression_seed, Integral)
                or compression_seed < 0
                or compression_seed + client_num - 1 > 2 ** 63 - 1):
            raise ValueError("compression_seed plus client indices must fit in [0, 2**63-1]")
        self.compression_seed = int(compression_seed)

        super().__init__(
            epoch_num=epoch_num,
            client_num=client_num,
            client_dataset_list=client_dataset_list,
            test_dataset=test_dataset,
            model=model,
            model_save_path=model_save_path,
            device=device,
            config=config,
        )
        self.compression_generators = []
        if self.variant == "random_contractive":
            for client_index in range(self.client_num):
                generator = torch.Generator(device=self.device)
                generator.manual_seed(self.compression_seed + client_index)
                self.compression_generators.append(generator)

    @torch.no_grad()
    def server_dispatch(self, t):
        if self.variant != "subgradient":
            return super().server_dispatch(t)

        # Match the inherited dispatch protocol, changing only the model step.
        server_model = self.server_config["model"]
        x_t = params_to_vec(server_model).detach().clone()
        g_list = [
            self.client_config_list[i]["server_g_vec"].detach().clone()
            for i in range(self.client_num)
        ]
        g_agg = self._aggregate_F(g_list)
        gamma = float(self.config["gamma"])
        lam = float(self.config["prox_lam"])
        # sign(0) = 0 is a valid subgradient of |x| at zero.  The L1 term is
        # applied once on the server, outside STORM, EF21 and robust aggregation.
        x_next = x_t - gamma * (g_agg + lam * torch.sign(x_t))

        self.server_config["x_t"] = x_t
        self.server_config["x_next"] = x_next
        self.server_config["x_history"].append(x_next.detach().clone())
        for i in range(self.client_num):
            self.client_config_list[i]["queue"].put({
                "type": "active", "x_t": x_t, "x_next": x_next,
            })

    def client_update(self, i, t):
        if self.variant != "random_contractive":
            return super().client_update(i, t)

        # Reproduce the core STORM/EF21 update.  The only algorithmic change is
        # the call to contractive_random_k in place of its module-global Top-k.
        msg = self.client_config_list[i]["queue"].get()
        assert msg["type"] == "active"
        x_t, x_next = msg["x_t"], msg["x_next"]
        client_model = self.client_config_list[i]["model"]
        client_model.to(self.device)
        batch = self._next_batch(i)

        vec_to_params(client_model, x_t)
        grad_t, _ = self._stoch_grad(client_model, batch)
        vec_to_params(client_model, x_next)
        grad_next, loss_next = self._stoch_grad(client_model, batch)
        v_old = self.client_config_list[i]["v_vec"]
        g_old = self.client_config_list[i]["g_vec"]
        v_new = update_momentum_estimate(
            v_old, grad_next, float(self.config["beta"]),
            momentum_type="storm", grad_old=grad_t,
        )

        c_i = contractive_random_k(
            v_new - g_old, self.compressor_metadata["k"], self.compression_generators[i],
        )
        self.client_config_list[i]["v_vec"] = v_new.detach().clone()
        self.client_config_list[i]["c_vec"] = c_i.detach().clone()
        self.client_config_list[i]["g_vec"] = (g_old + c_i).detach().clone()
        # This inherited diagnostic is a batch CE, not the composite objective.
        # The separate runner evaluates the same honest empirical CE + L1
        # objective for every variant without changing the training updates.
        self.record_data["epoch_train_loss"][t] += loss_next / self.client_num
