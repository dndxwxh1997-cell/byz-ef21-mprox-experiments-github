"""Adapter that calls the original five algorithms without the old framework.

The files in ``original_sources`` are byte-for-byte source snapshots.  At load
time only their import of FederatedLearning is removed from the AST; an inert
base is injected because its constructor/training loop are never called.
Original dispatch, client update, compressor and upload methods are called
directly.  The server aggregation below matches train_comparison.py's Ext
classes, including their existing regularization differences.

MARINA uploads its full accumulated g_new_vec, exactly as the original code
does.  Its internal Rand-k gradient difference is not the transmitted payload.
This is deliberate source compatibility, not a communication-efficient rewrite
of MARINA.  BatchNorm running buffers are restored around gradient calls as in
the separate CIFAR ablation package.  Nothing in this module runs at import.
"""

import ast
import copy
import hashlib
import math
import queue
import time
import types
from collections import defaultdict, deque
from pathlib import Path

import torch

if __package__:
    from .core import (AGGREGATORS, ATTACKS, approximate_inverse_normal,
                       geometric_median, parameters_to_vector,
                       vector_to_parameters, trimmed_mean, _require_finite)
    from .data_bn import preserve_bn_buffers, sync_device
else:
    from core import (AGGREGATORS, ATTACKS, approximate_inverse_normal,
                      geometric_median, parameters_to_vector,
                      vector_to_parameters, trimmed_mean, _require_finite)
    from data_bn import preserve_bn_buffers, sync_device


METHODS = ("BR-CSGD", "BR-DIANA", "Byz-VR-MARINA", "Byz-EF21-SGDM",
           "Byz-EF21-MPROX")
METHOD_IDS = ("br_csgd", "br_diana", "byz_vr_marina", "byz_ef21_sgdm", "byz_ef21_mprox")
METHOD_LABELS = dict(zip(METHOD_IDS, METHODS))
DEFAULT_GAMMA = {method: (0.005 if i < 3 else 0.01)
                 for i, method in enumerate(METHODS)}
_SOURCE_NAMES = dict(zip(METHODS, ("BR_CSGD", "BR_DIANA", "ByzVR_MARINA",
                                 "ByzEF21_SGDM", "ByzEF21MProx")))
_MODULE_CACHE = {}


def _load_original(method):
    """Load unchanged algorithm bodies with no imports of the old project.

    The source is trusted local project code.  The AST transformation is
    deliberately limited to exactly one known superclass import, and fails
    closed if that import changes.  Original constructors/global_init are
    bypassed by the adapter to reuse the paired DataLoaders and shared model.
    """
    if method in _MODULE_CACHE:
        return _MODULE_CACHE[method]
    name = _SOURCE_NAMES[method]
    path = Path(__file__).resolve().parent / "original_sources" / (name + ".py")
    source = path.read_bytes()
    tree = ast.parse(source.decode("utf-8-sig"), filename=str(path))
    removed = [node for node in tree.body if isinstance(node, ast.ImportFrom)
               and node.module == "framework.federated.base"
               and len(node.names) == 1
               and node.names[0].name == "FederatedLearning"]
    if len(removed) != 1:
        raise ValueError("Unexpected original superclass import in " + str(path))
    tree.body = [node for node in tree.body if node is not removed[0]]
    module = types.ModuleType("_cifar_original_" + name)
    module.__file__ = str(path)
    module.FederatedLearning = type("UnusedLegacyBase", (object,), {})
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), module.__dict__)
    if method == "Byz-VR-MARINA":
        original_full_grad = module._full_grad

        def protected_full_grad(model, dataset, device, batch_size=64):
            # Train-BN batch statistics are used by every original full-gradient
            # forward.  Restore persistent buffers at the end of the whole call.
            with preserve_bn_buffers(model), torch.enable_grad():
                gradient, loss = original_full_grad(model, dataset, device, batch_size)
            model._baseline_last_full_gradient = True
            _require_finite(gradient, "MARINA full-data gradient")
            if not math.isfinite(float(loss)):
                raise FloatingPointError("Non-finite MARINA full-data loss")
            return gradient, loss

        module._full_grad = protected_full_grad
    module._source_sha256 = hashlib.sha256(source).hexdigest()
    _MODULE_CACHE[method] = module
    return module


class BaselineEngine:
    """Expose the portable runner interface while executing legacy methods.

    Inherited behavior is intentionally explicit:
      * CSGD/DIANA main Ext updates do not apply the configured L1 penalty.
      * MARINA/SGDM apply its L1 subgradient in their original dispatch.
      * MPROX applies its original soft-thresholding proximal operator.
    Evaluation can still report CE + the same lambda*L1 for all methods, but
    that does not imply that all original methods optimize that same objective.
    """

    def __init__(self, model, client_loaders, method, aggregator, attack,
                 n_byzantine=9, gamma=None, beta=0.1, l1_lambda=1e-4,
                 compress_ratio=0.1, device=None, collect_message_metadata=True,
                 diana_alpha=0.01, prob_full=0.1, seed=42):
        method = METHOD_LABELS.get(method, method)
        if method not in METHODS:
            raise ValueError("Unknown baseline method: " + str(method))
        aggregator, attack = str(aggregator).upper(), str(attack).upper()
        if aggregator not in AGGREGATORS or attack not in ATTACKS:
            raise ValueError("Use RFA/CWTM aggregation and SF/IPM/LF/ALIE attack")
        self.loaders = list(client_loaders)
        self.n_clients = len(self.loaders)
        if (not self.n_clients or isinstance(n_byzantine, bool)
                or not isinstance(n_byzantine, int) or n_byzantine < 0
                or 2 * n_byzantine >= self.n_clients):
            raise ValueError("Require n_clients > 2*n_byzantine >= 0")
        if any(len(loader) == 0 for loader in self.loaders):
            raise ValueError("Each client must contain a full minibatch")
        gamma = DEFAULT_GAMMA[method] if gamma is None else gamma
        for name, value in (("gamma", gamma), ("diana_alpha", diana_alpha)):
            if not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(name + " must be finite and positive")
        if not math.isfinite(float(l1_lambda)) or float(l1_lambda) < 0:
            raise ValueError("l1_lambda must be finite and nonnegative")
        if not math.isfinite(float(beta)) or not 0 < float(beta) <= 1:
            raise ValueError("beta must lie in (0,1]")
        if not math.isfinite(float(prob_full)) or not 0 <= float(prob_full) <= 1:
            raise ValueError("prob_full must lie in [0,1]")
        if not math.isfinite(float(compress_ratio)) or not 0 < float(compress_ratio) <= 1:
            raise ValueError("compress_ratio must lie in (0,1]")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.method, self.variant = method, method
        self.method_id = METHOD_IDS[METHODS.index(method)]
        self.aggregator, self.attack = aggregator, attack
        self.n_byzantine = n_byzantine
        self.gamma, self.beta = float(gamma), float(beta)
        self.l1_lambda = float(l1_lambda)
        self.compress_ratio = float(compress_ratio)
        self.diana_alpha, self.prob_full = float(diana_alpha), float(prob_full)
        self.seed = seed
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.model = copy.deepcopy(model).to(self.device)
        if any(p.dtype != torch.float32 for p in self.model.parameters()):
            raise ValueError("This protocol requires FP32 parameters")
        self.dimension = sum(p.numel() for p in self.model.parameters())
        self.k = max(1, int(self.dimension * self.compress_ratio))
        self.collect_message_metadata = bool(collect_message_metadata)
        self.round_number, self.initialized = 0, False
        self.initialization_update_seconds = None
        self._module = _load_original(method)
        self._class = getattr(self._module, _SOURCE_NAMES[method])
        self._legacy = self._class.__new__(self._class)
        legacy = self._legacy
        legacy.device, legacy.client_num = self.device, self.n_clients
        legacy.momentum_type = "storm"
        legacy.config = dict(
            gamma=self.gamma, beta=self.beta, alpha=self.diana_alpha,
            prob_full=self.prob_full, prox_lam=self.l1_lambda, prox_type="l1",
            momentum_type="storm", compress_method="randk" if method in METHODS[:3] else "topk",
            compress_ratio=self.compress_ratio, compress_k=None,
            robust_agg=aggregator.lower(), assumed_byz=n_byzantine,
            byzantine_attack=False, attack_num=n_byzantine)
        legacy.server_config = {"model": self.model, "queue": queue.Queue(),
                                "d": self.dimension}
        legacy.record_data = {"epoch_train_loss": defaultdict(float)}
        legacy.client_config_list = []
        for loader in self.loaders:
            legacy.client_config_list.append(dict(
                dataset=loader.dataset, loader=loader, loader_iter=iter(loader),
                queue=queue.Queue(), model=copy.deepcopy(self.model)))

        def aggregate_bound(unused_legacy, vectors):
            return self._aggregate(vectors)

        def protected_stoch_grad(unused_legacy, client_model, batch):
            with preserve_bn_buffers(client_model), torch.enable_grad():
                gradient, loss = self._class._stoch_grad(legacy, client_model, batch)
            client_model._baseline_last_full_gradient = False
            _require_finite(gradient, "stochastic gradient")
            if not math.isfinite(float(loss)):
                raise FloatingPointError("Non-finite stochastic cross entropy")
            return gradient, loss

        legacy._aggregate_F = types.MethodType(aggregate_bound, legacy)
        legacy._stoch_grad = types.MethodType(protected_stoch_grad, legacy)
        honest_count = self.n_clients - self.n_byzantine
        probability = (honest_count - 1) / max(1, honest_count)
        self.alie_z = approximate_inverse_normal(min(max(probability, 0.5), 0.999))
        regularization = ("none_in_original_main_Ext_update" if method in METHODS[:2]
                          else "L1_proximal" if method == METHODS[-1] else "L1_subgradient")
        self.protocol = dict(
            method=self.method_id, method_label=method,
            original_source="original_sources/" + _SOURCE_NAMES[method] + ".py",
            original_source_sha256=self._module._source_sha256,
            reuse="original server_dispatch/client_update/client_upload called directly; Ext aggregation preserved",
            legacy_import_adapter="remove only FederatedLearning import; do not call legacy constructor/start",
            gamma=self.gamma, beta=self.beta, diana_alpha=self.diana_alpha, prob_full=self.prob_full,
            compression_method=legacy.config["compress_method"], compression_ratio=self.compress_ratio,
            compression_k=self.k, compression_dimension=self.dimension,
            compressed_values_are_rescaled=method in METHODS[:3],
            randk_formula="C(v)=(d/k)*v on a uniform size-k subset, zero elsewhere",
            randk_unbiased_variance_parameter_omega=self.dimension / self.k - 1,
            topk_formula="retain k largest absolute coordinates without rescaling",
            topk_contraction_parameter_alpha=self.k / self.dimension,
            regularization_update=regularization, configured_l1_lambda=self.l1_lambda,
            regularized_parameters="all parameters including biases and BN affine when update applies L1",
            common_objective_optimization=False,
            common_evaluation_objective="calibrated inference CE + lambda*L1 for every method",
            polyak_formula="v_new=beta*v_old+(1-beta)*grad_next",
            storm_formula="v_new=grad_next+(1-beta)*(v_old-grad_old)",
            bn_policy="train_batch_statistics_with_restored_running_buffers",
            initialization_is_attacked=False,
            initialization_oracle=("none" if method in METHODS[:2] else
                                   "full_client_dataset_train_BN_batch64" if method == METHODS[2]
                                   else "one_minibatch_per_client"),
            marina_uploaded_message="full accumulated g_new_vec on every round; NOT compressed gradient difference",
            marina_refresh_coins="independent Bernoulli(prob_full) for each client, torch CPU RNG",
            marina_full_gradient_batch_size=64,
            final_output_policy="curves and checkpoints use x_T; original train() terminal uniform-random iterate selection is not invoked",
            mprox_history_policy="bounded append sink retaining only latest iterate; history does not enter update equations",
            randomness="runner seeds global torch RNG; original torch.rand CPU / torch.randperm vector-device calls; independently seeded client loaders",
            rfa=dict(initialization="arithmetic_mean", input_weights="equal", max_iterations=100,
                     distance_floor=1e-10, absolute_iterate_displacement_tolerance=1e-7,
                     stop_branch_returns_previous_iterate=True, approximation_certificate=None),
            cwtm_trim_each_tail=self.n_byzantine, ipm_strength=0.1, alie_z=self.alie_z,
            alie_standard_deviation="sample, correction=1",
            lf_implementation="negative_honest_message_mean_proxy", labels_are_modified=False)

    def parameters_vector(self):
        return parameters_to_vector(self.model)

    def _aggregate(self, vectors):
        return (geometric_median(vectors) if self.aggregator == "RFA"
                else trimmed_mean(vectors, self.n_byzantine))

    @torch.no_grad()
    def _metadata(self, messages, payload_kind):
        if not self.collect_message_metadata:
            return []
        return [dict(client_id=i, nnz=int(torch.count_nonzero(message).item()),
                     dimension=self.dimension, is_byzantine=i < self.n_byzantine,
                     value_bits=32, payload_kind=payload_kind)
                for i, message in enumerate(messages)]

    def initialize(self):
        if self.initialized:
            raise RuntimeError("initialize() may only be called once")
        sync_device(self.device)
        tick = time.perf_counter()
        initial = self.parameters_vector()
        _require_finite(initial, "initial parameters")
        legacy, messages = self._legacy, []
        if self.method == "Byz-EF21-MPROX":
            # Original dispatch appends x_next for its train() terminal random
            # output.  This runner records x_t curves/checkpoints and never
            # calls that train() epilogue.  Keep the append interface without
            # retaining T dense model copies on the GPU.
            legacy.server_config["x_history"] = deque([initial.detach().clone()], maxlen=1)
        if self.method == "BR-DIANA":
            legacy.server_config["server_h_global"] = torch.zeros_like(initial)
        for i, client in enumerate(legacy.client_config_list):
            vector_to_parameters(client["model"], initial)
            if self.method == "BR-DIANA":
                client["h_vec"] = torch.zeros_like(initial)
                client["server_h_vec"] = torch.zeros_like(initial)
            elif self.method == "Byz-VR-MARINA":
                gradient, _ = self._module._full_grad(client["model"], client["dataset"], self.device)
                client["g_vec"] = gradient.detach().clone()
                client["server_g_vec"] = gradient.detach().clone()
                messages.append(gradient.detach().clone())
            elif self.method in METHODS[3:]:
                gradient, _ = legacy._stoch_grad(client["model"], legacy._next_batch(i))
                client["g_vec"] = gradient.detach().clone()
                client["v_vec"] = gradient.detach().clone()
                client["server_g_vec"] = gradient.detach().clone()
                messages.append(gradient.detach().clone())
        self.initialized = True
        sync_device(self.device)
        self.initialization_update_seconds = time.perf_counter() - tick
        return self._metadata(messages, "dense_initial_gradient")

    @torch.no_grad()
    def _attack_messages(self, messages):
        received = list(messages)
        if not self.n_byzantine:
            return received
        honest = received[self.n_byzantine:]
        if self.attack == "SF":
            for i in range(self.n_byzantine):
                received[i] = -received[i]
        elif self.attack in ("IPM", "LF"):
            forged = -torch.stack(honest).mean(dim=0) * (0.1 if self.attack == "IPM" else 1.0)
            for i in range(self.n_byzantine):
                received[i] = forged
        elif len(honest) > 1:
            stacked = torch.stack(honest)
            forged = stacked.mean(dim=0) + self.alie_z * stacked.std(dim=0)
            for i in range(self.n_byzantine):
                received[i] = forged
        else:
            for i in range(self.n_byzantine):
                received[i] = -received[i]
        return received

    @torch.no_grad()
    def _server_aggregate_ext(self, received):
        """The five train_comparison.py Ext server_aggregate bodies."""
        legacy = self._legacy
        if self.method == "BR-CSGD":
            aggregate = self._aggregate(received)
            next_parameters = legacy.server_config["x_t"] - self.gamma * aggregate
            vector_to_parameters(self.model, next_parameters)
        elif self.method == "BR-DIANA":
            aggregate = self._aggregate(received)
            server_h = legacy.server_config["server_h_global"]
            next_parameters = legacy.server_config["x_t"] - self.gamma * (server_h + aggregate)
            legacy.server_config["server_h_global"] = (server_h + self.diana_alpha * aggregate).detach().clone()
            for client, message in zip(legacy.client_config_list, received):
                client["server_h_vec"] = (client["server_h_vec"] + self.diana_alpha * message).detach().clone()
            vector_to_parameters(self.model, next_parameters)
        else:
            vector_to_parameters(self.model, legacy.server_config["x_next"])
            for client, message in zip(legacy.client_config_list, received):
                value = message if self.method == "Byz-VR-MARINA" else client["server_g_vec"] + message
                _require_finite(value, "server recovery state")
                client["server_g_vec"] = value.detach().clone()

    def step(self, round_number):
        if not self.initialized:
            raise RuntimeError("Call initialize() before step()")
        if (isinstance(round_number, bool) or not isinstance(round_number, int)
                or round_number != self.round_number + 1):
            raise ValueError("Rounds must be consecutive integers starting at one")
        sync_device(self.device)
        tick = time.perf_counter()
        t, legacy = round_number - 1, self._legacy
        self._class.server_dispatch(legacy, t)
        refresh = []
        gradient_forwards = []
        gradient_examples = []
        for i, client in enumerate(legacy.client_config_list):
            client["model"]._baseline_last_full_gradient = False
            self._class.client_update(legacy, i, t)
            full = self.method == "Byz-VR-MARINA" and client["model"]._baseline_last_full_gradient
            refresh.append(bool(full))
            if full:
                gradient_forwards.append(int(math.ceil(len(client["dataset"]) / 64)))
                gradient_examples.append(len(client["dataset"]))
            else:
                calls = 2 if self.method in ("Byz-VR-MARINA", "Byz-EF21-MPROX") else 1
                gradient_forwards.append(calls)
                gradient_examples.append(calls * self.loaders[i].batch_size)
        for i in range(self.n_clients):
            self._class.client_upload(legacy, i, t)
        uploaded = [legacy.server_config["queue"].get_nowait() for _ in range(self.n_clients)]
        if [package["index"] for package in uploaded] != list(range(self.n_clients)):
            raise RuntimeError("Original upload queue changed client ordering")
        key = ("delta_vec" if self.method == "BR-DIANA" else
               "g_new_vec" if self.method == "Byz-VR-MARINA" else "c_vec")
        messages = [package[key] for package in uploaded]
        received = self._attack_messages(messages)
        for message in received:
            _require_finite(message, "post-attack uploaded message")
        self._server_aggregate_ext(received)
        _require_finite(self.parameters_vector(), "updated parameters")
        self.round_number = round_number
        sync_device(self.device)
        update_seconds = time.perf_counter() - tick
        kind = ("randk_gradient" if self.method == "BR-CSGD" else
                "randk_diana_shift_increment" if self.method == "BR-DIANA" else
                "marina_full_accumulated_estimate" if self.method == "Byz-VR-MARINA" else
                "ef21_increment")
        return dict(
            round=round_number, messages=self._metadata(received, kind),
            pre_attack_messages=self._metadata(messages, kind),
            batch_loss=float(legacy.record_data["epoch_train_loss"][t]),
            update_seconds=update_seconds,
            gradient_evaluations_per_client=sum(gradient_forwards) / self.n_clients,
            gradient_batch_forwards_by_client=gradient_forwards,
            gradient_examples_by_client=gradient_examples,
            marina_full_refresh_by_client=refresh,
            marina_full_refresh_clients=sum(refresh))
