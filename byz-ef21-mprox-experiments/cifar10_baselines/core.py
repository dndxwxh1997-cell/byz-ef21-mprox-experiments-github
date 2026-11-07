"""Portable numerical core for the four CIFAR-10/ResNet-20 ablations.

The update equations are extracted from the existing experiment's
ByzEF21MProx.py, component_ablation.py, sgdm_polyak_ablation.py,
noef21_ablation.py and train_comparison.py.  No old module is imported:
those entry points also load unrelated model/data dependencies.

The intentional model-specific policy is stateless train-mode BatchNorm:
batch statistics and trainable affine parameters are used for gradients,
but running buffers are restored after every gradient call.  Evaluation
and calibration belong to the independent data_bn/runner code.

This remains a sequential, in-process federated simulator.  Returned
message metadata describe the logical messages accepted by the server;
there is no network transport or quantization in this file.
"""

import copy
import math
import time

import torch
from torch import nn

if __package__:
    from .data_bn import preserve_bn_buffers, sync_device
else:
    from data_bn import preserve_bn_buffers, sync_device


VARIANTS = ("full", "polyak", "subgradient", "no_ef21")
AGGREGATORS = ("RFA", "CWTM")
ATTACKS = ("SF", "IPM", "LF", "ALIE")


@torch.no_grad()
def parameters_to_vector(model):
    """Return a detached copy; BN affine parameters are included, buffers are not."""
    return torch.cat([parameter.detach().reshape(-1) for parameter in model.parameters()]).clone()


@torch.no_grad()
def vector_to_parameters(model, vector):
    offset = 0
    for parameter in model.parameters():
        size = parameter.numel()
        parameter.copy_(vector[offset:offset + size].view_as(parameter))
        offset += size
    if offset != vector.numel():
        raise ValueError("Parameter-vector dimension does not match the model")


@torch.no_grad()
def topk_compress(vector, ratio):
    """The original unscaled compressor, retaining floor(ratio*d) coordinates."""
    k = max(1, int(vector.numel() * ratio))
    _, indices = torch.topk(vector.abs(), k, largest=True, sorted=False)
    compressed = torch.zeros_like(vector)
    compressed[indices] = vector[indices]
    return compressed


@torch.no_grad()
def geometric_median(vectors, max_iter=100, tol=1e-7):
    """Original smoothed Weiszfeld routine, including its stopping-branch return.

    It deliberately returns the previous iterate when displacement < tol,
    because the existing implementation breaks before assigning y_new.
    """
    stacked = torch.stack(vectors, dim=0)
    estimate = stacked.mean(dim=0)
    for _ in range(max_iter):
        distances = torch.norm(stacked - estimate.unsqueeze(0), dim=1, keepdim=True)
        distances = torch.clamp(distances, min=1e-10)
        weights = 1.0 / distances
        next_estimate = (weights * stacked).sum(dim=0) / weights.sum()
        if torch.norm(next_estimate - estimate) < tol:
            break
        estimate = next_estimate
    return estimate


@torch.no_grad()
def trimmed_mean(vectors, trim_num):
    """Original CWTM, dropping the configured number from each coordinate tail."""
    stacked = torch.stack(vectors, dim=0)
    count = stacked.shape[0]
    trim_num = min(trim_num, count // 2 - 1)
    if trim_num <= 0:
        return stacked.mean(dim=0)
    ordered, _ = torch.sort(stacked, dim=0)
    return ordered[trim_num:count - trim_num].mean(dim=0)


def approximate_inverse_normal(probability):
    """Same rational approximation and constants as old train_comparison.py."""
    if probability <= 0.0:
        return -3.0
    if probability >= 1.0:
        return 3.0
    if probability < 0.5:
        return -approximate_inverse_normal(1.0 - probability)
    t = math.sqrt(-2.0 * math.log(1.0 - probability))
    c0, c1, c2 = 2.515517, 0.802853, 0.010328
    d1, d2, d3 = 1.432788, 0.189269, 0.001308
    return t - (c0 + c1 * t + c2 * t * t) / (
        1.0 + d1 * t + d2 * t * t + d3 * t * t * t)


def _require_finite(vector, description):
    if not bool(torch.isfinite(vector).all().item()):
        raise FloatingPointError("Non-finite " + description)


class AblationEngine:
    """Keep the old numerical update order; expose communication observations.

    ``initialize`` consumes one minibatch per client, without an attack.
    ``step(t)`` first updates x using the stored server estimates, computes
    the next client messages, applies the chosen message attack, and then
    accumulates/replaces the server estimates.  Thus round-t evaluation is
    performed after the complete round, as in the earlier experiments.

    The Polyak convention is specifically the original SGDM convention:
    beta is the weight of OLD momentum, unlike a fresh-gradient convention.
    No history-dependent BN buffers or optimizer state are communicated.
    """

    def __init__(self, model, client_loaders, variant, aggregator, attack,
                 n_byzantine=9, gamma=0.01, beta=0.1, l1_lambda=1e-4,
                 compress_ratio=0.1, device=None, collect_message_metadata=True):
        if variant not in VARIANTS:
            raise ValueError("Unknown ablation variant: " + str(variant))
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
            raise ValueError("Each client must contain at least one full minibatch")
        for name, value in (("gamma", gamma), ("l1_lambda", l1_lambda)):
            if not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(name + " must be finite and positive")
        if not math.isfinite(float(beta)) or not 0 < float(beta) <= 1:
            raise ValueError("beta must lie in (0,1]")
        if not math.isfinite(float(compress_ratio)) or not 0 < float(compress_ratio) <= 1:
            raise ValueError("compress_ratio must lie in (0,1]")
        self.variant, self.aggregator, self.attack = variant, aggregator, attack
        self.n_byzantine = n_byzantine
        self.gamma, self.beta = float(gamma), float(beta)
        self.l1_lambda, self.compress_ratio = float(l1_lambda), float(compress_ratio)
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.model = copy.deepcopy(model).to(self.device)
        if any(parameter.dtype != torch.float32 for parameter in self.model.parameters()):
            raise ValueError("This protocol requires FP32 parameters; AMP/quantization are not enabled")
        self.dimension = sum(parameter.numel() for parameter in self.model.parameters())
        self.k = max(1, int(self.dimension * self.compress_ratio))
        self.collect_message_metadata = bool(collect_message_metadata)
        self.client_models = [copy.deepcopy(self.model) for _ in self.loaders]
        self.iterators = [iter(loader) for loader in self.loaders]
        self.v = []
        self.g = []
        self.server_g = []
        self.round_number = 0
        self.initialized = False
        self.initialization_update_seconds = None
        honest_count = self.n_clients - self.n_byzantine
        probability = (honest_count - 1) / max(1, honest_count)
        self.alie_z = approximate_inverse_normal(min(max(probability, 0.5), 0.999))
        self.protocol = {
            "polyak_formula": "v_new = beta*v_old + (1-beta)*grad_next",
            "storm_formula": "v_new = grad_next + (1-beta)*(v_old-grad_old)",
            "same_minibatch_gradient_pair": True,
            "rfa": {"initialization": "arithmetic_mean", "input_weights": "equal",
                    "max_iterations": 100, "distance_floor": 1e-10,
                    "absolute_iterate_displacement_tolerance": 1e-7,
                    "stop_branch_returns_previous_iterate": True,
                    "approximation_certificate": None},
            "cwtm_trim_each_tail": self.n_byzantine,
            "ipm_strength": 0.1, "alie_z": self.alie_z,
            "alie_standard_deviation": "sample, correction=1",
            "lf_implementation": "negative_honest_message_mean_proxy",
            "labels_are_modified": False, "initialization_is_attacked": False,
            "bn_policy": "train_batch_statistics_with_restored_running_buffers",
            "regularized_parameters": "all_parameters_including_biases_and_BN_affine",
            "compressed_values_are_rescaled": False,
        }

    def parameters_vector(self):
        return parameters_to_vector(self.model)

    def _next_batch(self, client_id):
        try:
            return next(self.iterators[client_id])
        except StopIteration:
            self.iterators[client_id] = iter(self.loaders[client_id])
            return next(self.iterators[client_id])

    def _gradient(self, model, batch):
        model.train()
        model.zero_grad(set_to_none=True)
        inputs, labels = batch
        inputs, labels = inputs.to(self.device), labels.to(self.device)
        # STORM evaluates old/new weights on this exact same batch.  Restoring
        # BN buffers removes the extra persistent state update from that pair.
        with preserve_bn_buffers(model), torch.enable_grad():
            logits = model(inputs)
            loss = nn.CrossEntropyLoss()(logits, labels)
            loss.backward()
            gradient = torch.cat([
                torch.zeros_like(parameter).reshape(-1) if parameter.grad is None
                else parameter.grad.detach().reshape(-1)
                for parameter in model.parameters()
            ]).clone()
            scalar_loss = loss.item()
        if not math.isfinite(scalar_loss):
            raise FloatingPointError("Non-finite stochastic cross entropy")
        _require_finite(gradient, "stochastic gradient")
        return gradient, scalar_loss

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
            raise RuntimeError("initialize() may only be called once per engine")
        sync_device(self.device)
        started = time.perf_counter()
        initial = self.parameters_vector()
        _require_finite(initial, "initial parameters")
        messages = []
        for client_id, client_model in enumerate(self.client_models):
            vector_to_parameters(client_model, initial)
            gradient, _ = self._gradient(client_model, self._next_batch(client_id))
            message = (topk_compress(gradient, self.compress_ratio)
                       if self.variant == "no_ef21" else gradient)
            self.v.append(gradient.detach().clone())
            self.g.append(message.detach().clone())
            self.server_g.append(message.detach().clone())
            messages.append(message.detach().clone())
        self.initialized = True
        sync_device(self.device)
        self.initialization_update_seconds = time.perf_counter() - started
        kind = ("compressed_initial_estimate" if self.variant == "no_ef21"
                else "dense_initial_gradient")
        return self._metadata(messages, kind)

    @torch.no_grad()
    def _attack_messages(self, messages):
        # Replace references in a separate list, never mutate the client's
        # pre-attack message/local recovery vector in-place.
        received = list(messages)
        if self.n_byzantine == 0:
            return received
        honest = received[self.n_byzantine:]
        if self.attack == "SF":
            for i in range(self.n_byzantine):
                received[i] = -received[i]
        elif self.attack in ("IPM", "LF"):
            honest_mean = torch.stack(honest, dim=0).mean(dim=0)
            strength = 0.1 if self.attack == "IPM" else 1.0
            forged = -strength * honest_mean
            for i in range(self.n_byzantine):
                received[i] = forged
        elif len(honest) > 1:
            stacked = torch.stack(honest, dim=0)
            forged = stacked.mean(dim=0) + self.alie_z * stacked.std(dim=0)
            for i in range(self.n_byzantine):
                received[i] = forged
        else:
            for i in range(self.n_byzantine):
                received[i] = -received[i]
        return received

    def step(self, round_number):
        if not self.initialized:
            raise RuntimeError("Call initialize() before step()")
        if (isinstance(round_number, bool) or not isinstance(round_number, int)
                or round_number != self.round_number + 1):
            raise ValueError("Rounds must be consecutive integers starting at one")
        sync_device(self.device)
        started = time.perf_counter()
        current = self.parameters_vector()
        with torch.no_grad():
            aggregate = (geometric_median(self.server_g) if self.aggregator == "RFA"
                         else trimmed_mean(self.server_g, self.n_byzantine))
            _require_finite(aggregate, "robust aggregate")
            if self.variant == "subgradient":
                next_parameters = current - self.gamma * (
                    aggregate + self.l1_lambda * torch.sign(current))
            else:
                candidate = current - self.gamma * aggregate
                next_parameters = torch.sign(candidate) * torch.clamp(
                    torch.abs(candidate) - self.gamma * self.l1_lambda, min=0.0)
            _require_finite(next_parameters, "updated model parameters")

        messages, batch_losses = [], []
        for client_id, client_model in enumerate(self.client_models):
            batch = self._next_batch(client_id)
            old_gradient = None
            if self.variant != "polyak":
                vector_to_parameters(client_model, current)
                old_gradient, _ = self._gradient(client_model, batch)
            vector_to_parameters(client_model, next_parameters)
            next_gradient, next_loss = self._gradient(client_model, batch)
            with torch.no_grad():
                if self.variant == "polyak":
                    next_v = self.beta * self.v[client_id] + (1.0 - self.beta) * next_gradient
                else:
                    next_v = next_gradient + (1.0 - self.beta) * (
                        self.v[client_id] - old_gradient)
                _require_finite(next_v, "client momentum estimate")
                compression_input = (next_v if self.variant == "no_ef21"
                                     else next_v - self.g[client_id])
                message = topk_compress(compression_input, self.compress_ratio).detach().clone()
                next_g = (message if self.variant == "no_ef21"
                          else self.g[client_id] + message)
                _require_finite(next_g, "client recovery state")
                self.v[client_id] = next_v.detach().clone()
                self.g[client_id] = next_g.detach().clone()
                messages.append(message)
                batch_losses.append(next_loss)

        received = self._attack_messages(messages)
        with torch.no_grad():
            for client_id, message in enumerate(received):
                _require_finite(message, "post-attack uploaded message")
                updated = (message if self.variant == "no_ef21"
                           else self.server_g[client_id] + message)
                _require_finite(updated, "server recovery state")
                self.server_g[client_id] = updated.detach().clone()
            vector_to_parameters(self.model, next_parameters)
        self.round_number = int(round_number)
        sync_device(self.device)
        update_seconds = time.perf_counter() - started
        # nnz bookkeeping is deliberately after the update timer.  The runner
        # includes it in wall time, not in numerical optimization time.
        kind = "direct_topk_storm" if self.variant == "no_ef21" else "ef21_increment"
        return {
            "round": self.round_number,
            "messages": self._metadata(received, kind),
            "pre_attack_messages": self._metadata(messages, kind),
            "batch_loss": sum(batch_losses) / self.n_clients,
            "update_seconds": update_seconds,
            "gradient_evaluations_per_client": 1 if self.variant == "polyak" else 2,
        }
