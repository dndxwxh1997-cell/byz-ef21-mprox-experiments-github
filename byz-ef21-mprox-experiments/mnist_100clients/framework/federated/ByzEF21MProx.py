import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from framework.federated.base import FederatedLearning


# --------------------------
# vector helpers
# --------------------------
def params_to_vec(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.data.view(-1) for p in model.parameters()], dim=0)

def vec_to_params(model: nn.Module, vec: torch.Tensor):
    offset = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(vec[offset:offset+n].view_as(p.data))
        offset += n

def grads_to_vec(model: nn.Module) -> torch.Tensor:
    gs = []
    for p in model.parameters():
        if p.grad is None:
            gs.append(torch.zeros_like(p.data).view(-1))
        else:
            gs.append(p.grad.data.view(-1))
    return torch.cat(gs, dim=0)


@torch.no_grad()
def update_momentum_estimate(
    v_old: torch.Tensor,
    grad_next: torch.Tensor,
    beta: float,
    momentum_type: str = "storm",
    grad_old: torch.Tensor = None,
) -> torch.Tensor:
    """Change only the local gradient estimator for momentum ablations.

    Heavy-ball uses a normalized update, so beta is the fresh-gradient
    weight and 1-beta is the retained momentum in both enabled modes.
    STORM requires gradients on the same minibatch at the old and new model.
    """
    if momentum_type == "none":
        return grad_next
    if momentum_type not in ("storm", "heavy_ball"):
        raise ValueError(f"Unknown momentum_type: {momentum_type}")
    if not 0.0 < beta <= 1.0:
        raise ValueError("beta must be in (0, 1] when momentum is enabled")
    if momentum_type == "heavy_ball":
        return (1.0 - beta) * v_old + beta * grad_next
    if grad_old is None:
        raise ValueError("STORM requires grad_old on the same minibatch as grad_next")
    return grad_next + (1.0 - beta) * (v_old - grad_old)


@torch.no_grad()
def prox_operator(x: torch.Tensor, gamma: float, prox_type: str = "none", lam: float = 0.0) -> torch.Tensor:
    """
    prox_{gamma r}(x)
    - none: identity
    - l2: r(x)=(lam/2)||x||^2  => prox = x/(1+gamma*lam)
    - l1: r(x)=lam||x||_1      => soft threshold
    """
    if prox_type is None or prox_type == "none":
        return x
    if prox_type == "l2":
        return x / (1.0 + gamma * lam)
    if prox_type == "l1":
        return torch.sign(x) * torch.clamp(torch.abs(x) - gamma * lam, min=0.0)
    raise ValueError(f"Unknown prox_type: {prox_type}")


@torch.no_grad()
def compress(v: torch.Tensor, method: str = "topk", ratio: float = 0.1) -> torch.Tensor:
    """
    C(v)
    - none: no compression
    - topk: keep largest |v| fraction, others 0
    - sign: 1-bit sign with mean magnitude
    """
    if method is None or method == "none":
        return v
    if method == "topk":
        k = max(1, int(v.numel() * ratio))
        _, idx = torch.topk(v.abs(), k, largest=True, sorted=False)
        out = torch.zeros_like(v)
        out[idx] = v[idx]
        return out
    if method == "sign":
        scale = v.abs().mean()
        return scale * torch.sign(v)
    raise ValueError(f"Unknown compress method: {method}")


@torch.no_grad()
def multi_krum_vectors(vec_list, f: int, multi: int = 1) -> torch.Tensor:
    """
    Multi-Krum on vectors (m,d). f is assumed byzantine count.
    """
    m = len(vec_list)
    G = torch.stack(vec_list, dim=0)      # (m,d)
    dist = torch.cdist(G, G, p=2) ** 2    # (m,m)

    nb = max(1, m - f - 2)
    scores = []
    for i in range(m):
        vals, _ = torch.topk(dist[i], k=nb + 1, largest=False)  # include self(0)
        scores.append(vals[1:].sum())
    scores = torch.stack(scores)

    _, idx = torch.topk(scores, k=min(multi, m), largest=False)
    return G[idx].mean(dim=0)


class ByzEF21MProx(FederatedLearning):
    """
    Implements Algorithm 1 Byz-EF21-MPROX in your queue-style framework.

    Server stores:
      - model (x^t)
      - per-client server_g_vec (server's copy of g_i^t, used for Line 4 aggregation)

    Client stores:
      - g_vec  (client's local copy of g_i^t, used for Line 7 compression)
      - v_vec  (v_i^t)

    NOTE: g_vec and server_g_vec are separated to correctly handle byzantine
    attacks. Under attack, the server's c_i may be tampered, so the server's
    g_i diverges from the honest client's g_i. If they shared memory, the
    attack would corrupt the honest client's local state.
    """

    def __init__(
        self,
        epoch_num: int,
        client_num: int,
        client_dataset_list: list,
        test_dataset: Dataset,
        model: nn.Module,
        model_save_path: str = None,
        device: torch.device = torch.device("cpu"),
        config: dict = None,
    ):
        if config is None:
            config = {
                "batch_size": 10,            # b
                "gamma": 0.01,               # γ
                "beta": 0.9,                 # β in (0,1)
                "momentum_type": "storm",    # storm / heavy_ball / none
                "compress_method": "topk",   # C
                "compress_ratio": 0.1,
                "prox_type": "l1",         # prox_{γ r}
                "prox_lam": 0.01,
                "robust_agg": "krum",        # F
                "assumed_byz": 2,            # f for krum
                "krum_multi": 4,
                "byzantine_attack": False,   # optional attack on c_i
                "attack_num": 2,
                "attack_type": "sign_flip",  # sign_flip / same_value / gaussian
            }

        self.momentum_type = config.get("momentum_type", "storm")
        if self.momentum_type not in ("storm", "heavy_ball", "none"):
            raise ValueError(f"Unknown momentum_type: {self.momentum_type}")
        if self.momentum_type != "none" and not 0.0 < float(config["beta"]) <= 1.0:
            raise ValueError("beta must be in (0, 1] when momentum is enabled")

        super(ByzEF21MProx, self).__init__(
            name="ByzEF21MProx",
            epoch_num=epoch_num,
            client_num=client_num,
            client_dataset_list=client_dataset_list,
            test_dataset=test_dataset,
            model=model,
            model_save_path=model_save_path,
            device=device,
            config=config,
        )

        self.train_record = {
            "epoch_train_loss": [],
            "epoch_test_loss": [],
            "epoch_test_score": [],
        }

    def global_init(self):
        super(ByzEF21MProx, self).global_init()

        server_model = self.server_config["model"]
        server_model.to(self.device)
        d = sum(p.numel() for p in server_model.parameters())
        self.server_config["d"] = d

        # [FIX] client-side g_vec / v_vec  AND  server-side server_g_vec (separated)
        for i in range(self.client_num):
            self.client_config_list[i]["g_vec"] = torch.zeros(d, device=self.device)
            self.client_config_list[i]["v_vec"] = torch.zeros(d, device=self.device)
            self.client_config_list[i]["server_g_vec"] = torch.zeros(d, device=self.device)

        # dataloader iter per client
        bs = int(self.config["batch_size"])
        data_seed = self.config.get("data_seed")
        for i in range(self.client_num):
            ds = self.client_config_list[i]["dataset"]
            loader_kwargs = {}
            if data_seed is not None:
                # Keep minibatch order independent of model/attack RNG usage.
                generator = torch.Generator()
                generator.manual_seed(int(data_seed) + i)
                loader_kwargs["generator"] = generator
            loader = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True,
                                **loader_kwargs)
            self.client_config_list[i]["loader"] = loader
            self.client_config_list[i]["loader_iter"] = iter(loader)

        # -------- Algorithm initialization (Line 2) --------
        # for each honest worker: v_i^0 = g_i^0 = 1/b sum grad at x^0 using minibatch
        x0 = params_to_vec(server_model).detach().clone()

        # [FIX-Line12] initialize x_history to collect all x^t for output sampling
        self.server_config["x_history"] = [x0.detach().clone()]

        for i in range(self.client_num):
            client_model = self.client_config_list[i]["model"]
            client_model.to(self.device)
            vec_to_params(client_model, x0)

            batch = self._next_batch(i)
            gi0, loss0 = self._stoch_grad(client_model, batch)
            self.client_config_list[i]["g_vec"] = gi0.detach().clone()
            self.client_config_list[i]["v_vec"] = gi0.detach().clone()
            # server's copy starts identical
            self.client_config_list[i]["server_g_vec"] = gi0.detach().clone()

    def _next_batch(self, i: int):
        it = self.client_config_list[i]["loader_iter"]
        loader = self.client_config_list[i]["loader"]
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            self.client_config_list[i]["loader_iter"] = it
            batch = next(it)
        return batch

    def _stoch_grad(self, model, batch):
        model.train()
        model.zero_grad(set_to_none=True)

        x, y = batch
        x, y = x.to(self.device), y.to(self.device)

        out = model(x)
        loss = nn.CrossEntropyLoss()(out, y)
        loss.backward()

        grad_vec = grads_to_vec(model)
        return grad_vec, loss.item()

    def _aggregate_F(self, g_list):
        if self.config.get("robust_agg", "krum") == "mean":
            return torch.stack(g_list, dim=0).mean(dim=0)

        if self.config.get("robust_agg", "krum") == "krum":
            f = int(self.config.get("assumed_byz", 0))
            multi = int(self.config.get("krum_multi", 1))
            return multi_krum_vectors(g_list, f=f, multi=multi)

        raise ValueError(f"Unknown robust_agg: {self.config.get('robust_agg')}")

    # --------------------------
    # main training loop
    # --------------------------
    def train(self):
        T = self.epoch_num
        for t in range(T):
            print(f"round {t}, train start", flush=True)

            # (Line 4) server computes g^t and x^{t+1}
            self.server_dispatch(t)

            # (Line 5-8) each client computes c_i^{t+1} and local update
            for i in range(self.client_num):
                self.client_update(i, t)

            # client uploads c_i^{t+1}
            for i in range(self.client_num):
                self.client_upload(i, t)

            # (Line 10) server updates server_g_i^{t+1}
            self.server_aggregate(t)

            # test
            loss, score = self.test()
            self.record_data["epoch_test_loss"][t] = loss
            self.record_data["epoch_test_score"][t] = score
            print(f"round {t}, test loss: {loss}, test score: {score}", flush=True)
            print(f"round {t}, train complete\n", flush=True)

        # -------- [FIX-Line12] Output x_hat_T --------
        # Choose x_hat uniformly at random from {x^0, x^1, ..., x^{T}}
        x_history = self.server_config["x_history"]
        rand_idx = np.random.randint(0, len(x_history))
        x_hat = x_history[rand_idx]
        server_model = self.server_config["model"]
        vec_to_params(server_model, x_hat)
        print(f"[Line 12] Output x_hat selected from round {rand_idx} / {len(x_history)}")

    def server_dispatch(self, t: int):
        server_model = self.server_config["model"]
        x_t = params_to_vec(server_model).detach().clone()

        # [FIX] Line 4: use server-side server_g_vec for robust aggregation
        g_list = [self.client_config_list[i]["server_g_vec"].detach().clone()
                  for i in range(self.client_num)]
        g_agg = self._aggregate_F(g_list)

        gamma = float(self.config["gamma"])
        prox_type = self.config.get("prox_type", "none")
        prox_lam = float(self.config.get("prox_lam", 0.0))

        # x^{t+1} = prox(x^t - γ g^t)
        x_next = prox_operator(x_t - gamma * g_agg, gamma=gamma, prox_type=prox_type, lam=prox_lam)

        # save for clients
        self.server_config["x_t"] = x_t
        self.server_config["x_next"] = x_next

        # [FIX-Line12] record x^{t+1} into history
        self.server_config["x_history"].append(x_next.detach().clone())

        # dispatch x^t and x^{t+1}
        for i in range(self.client_num):
            self.client_config_list[i]["queue"].put({
                "type": "active",
                "x_t": x_t,
                "x_next": x_next,
            })

    def client_update(self, i: int, t: int):
        msg = self.client_config_list[i]["queue"].get()
        assert msg["type"] == "active"
        x_t = msg["x_t"]
        x_next = msg["x_next"]

        client_model = self.client_config_list[i]["model"]
        client_model.to(self.device)

        # STORM uses the same minibatch at both model iterates.
        # Heavy-ball and no-momentum need only the new-model gradient.
        batch = self._next_batch(i)

        grad_t = None
        if self.momentum_type == "storm":
            vec_to_params(client_model, x_t)
            grad_t, _ = self._stoch_grad(client_model, batch)

        # grad at x^{t+1}
        vec_to_params(client_model, x_next)
        grad_next, loss_next = self._stoch_grad(client_model, batch)

        beta = float(self.config["beta"]) if self.momentum_type != "none" else 1.0
        v_old = self.client_config_list[i]["v_vec"]
        g_old = self.client_config_list[i]["g_vec"]   # client's local g_i^t

        # (Line 6) use STORM by default, or its controlled ablation.
        v_new = update_momentum_estimate(
            v_old, grad_next, beta, momentum_type=self.momentum_type,
            grad_old=grad_t,
        )

        # (Line 7) c_i^{t+1} = C(v_i^{t+1} - g_i^t)
        delta = v_new - g_old
        c_i = compress(delta, method=self.config["compress_method"],
                       ratio=float(self.config["compress_ratio"]))

        # store new v and message c
        self.client_config_list[i]["v_vec"] = v_new.detach().clone()
        self.client_config_list[i]["c_vec"] = c_i.detach().clone()

        # [FIX-Line8] client locally updates g_i^{t+1} = g_i^t + c_i^{t+1}
        self.client_config_list[i]["g_vec"] = (g_old + c_i).detach().clone()

        # 记录训练loss
        self.record_data['epoch_train_loss'][t] += loss_next / self.client_num

    def client_upload(self, i: int, t: int):
        server_queue = self.server_config["queue"]
        server_queue.put({
            "index": i,
            "c_vec": self.client_config_list[i]["c_vec"],
        })

    def server_aggregate(self, t: int):
        server_queue = self.server_config["queue"]
        server_model = self.server_config["model"]
        server_model.to(self.device)

        # update server model to x^{t+1}
        x_next = self.server_config["x_next"]
        vec_to_params(server_model, x_next)

        # receive all c_i
        recv = []
        for _ in range(self.client_num):
            recv.append(server_queue.get())

        # optional byzantine attack on uploaded c_i
        if self.config.get("byzantine_attack", False) and self.config.get("attack_num", 0) > 0:
            attack_num = int(self.config["attack_num"])
            atype = self.config.get("attack_type", "sign_flip")
            for k in range(min(attack_num, len(recv))):
                if atype == "sign_flip":
                    recv[k]["c_vec"] = -recv[k]["c_vec"]
                elif atype == "same_value":
                    recv[k]["c_vec"] = torch.zeros_like(recv[k]["c_vec"])
                elif atype == "gaussian":
                    recv[k]["c_vec"] = torch.randn_like(recv[k]["c_vec"])

        # [FIX-Line10] server updates its own copy: server_g_i^{t+1} = server_g_i^t + c_i^{t+1}
        # NOTE: c_i here may have been tampered by byzantine attack above;
        # this only affects the server's copy (server_g_vec), not the honest
        # client's local g_vec, so honest workers are not corrupted.
        for pkg in recv:
            idx = pkg["index"]
            c_i = pkg["c_vec"]
            self.client_config_list[idx]["server_g_vec"] = (
                self.client_config_list[idx]["server_g_vec"] + c_i
            ).detach().clone()
