"""Logical uplink payload accounting and first-observed accuracy targets.

The primary metric is exactly B_T = sum_{t=1}^T sum_{i in A_t} b_ti / n.
The denominator is the total client count, including inactive clients.  Values
are bits/client.  Initialization and downlink are never included in B_T.
This is a stated lossless payload model, not a NIC traffic measurement.
"""

import math
from numbers import Integral


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError("{} must be an integer >= {}".format(name, minimum))
    return int(value)


def payload_bits_from_support(d, nnz, value_bits=32, index_bits=32,
                              encoding="adaptive"):
    """Return payload bits for an uploaded vector without changing its values.

    ``sparse`` sends nonzero coordinate/value pairs; zero values are omitted.
    ``dense`` sends d scalar values. ``adaptive`` chooses the shorter form.
    Round/client identifiers, framing, RPC/TCP headers and retransmissions are
    excluded, as are any attack-oracle knowledge acquisition costs.
    """
    d = _integer(d, "dimension", 1)
    nnz = _integer(nnz, "nnz")
    value_bits = _integer(value_bits, "value_bits", 1)
    index_bits = _integer(index_bits, "index_bits", 1)
    if nnz > d:
        raise ValueError("nnz cannot exceed the vector dimension")
    if d > 2 ** index_bits:
        raise ValueError("index_bits cannot address every coordinate")
    sparse_bits = nnz * (value_bits + index_bits)
    dense_bits = d * value_bits
    if encoding == "sparse":
        return sparse_bits
    if encoding == "dense":
        return dense_bits
    if encoding == "adaptive":
        return min(sparse_bits, dense_bits)
    raise ValueError("encoding must be adaptive, sparse or dense")


class CommunicationLedger:
    """Accumulate actual participating clients' post-attack upload payloads.

    Each message is a mapping with ``client_id``, ``nnz`` and
    ``is_byzantine``. The optional ``dimension`` must equal this ledger's d.
    An optional ``encoding`` overrides the default, for example dense initial
    gradients versus sparse initial Top-k estimates.
    Initial messages are recorded with record_initialization(); training
    messages with record_round(1, ...), record_round(2, ...), and so on.
    Nonparticipating clients contribute zero; n is never replaced by |A_t|.
    """

    def __init__(self, n, dimension, value_bits=32, index_bits=32,
                 encoding="adaptive"):
        self.n = _integer(n, "n", 1)
        self.dimension = _integer(dimension, "dimension", 1)
        self.value_bits = _integer(value_bits, "value_bits", 1)
        self.index_bits = _integer(index_bits, "index_bits", 1)
        payload_bits_from_support(self.dimension, 0, self.value_bits,
                                  self.index_bits, encoding)
        self.encoding = encoding
        self.round = 0
        self.total_bits = 0
        self.honest_bits = 0
        self.byzantine_bits = 0
        self.initialization = None
        self.last_messages = []
        self.last_round = dict(total_bits=0, honest_bits=0, byzantine_bits=0,
                               active_clients=0)

    def _count_messages(self, messages):
        details, seen = [], set()
        total = honest = byzantine = 0
        for message in messages:
            client_id = _integer(message["client_id"], "client_id")
            if client_id >= self.n or client_id in seen:
                raise ValueError("client_id must be unique and in [0, n)")
            seen.add(client_id)
            if message.get("dimension", self.dimension) != self.dimension:
                raise ValueError("Message dimension differs from ledger")
            is_byzantine = message["is_byzantine"]
            if type(is_byzantine) is not bool:
                raise ValueError("is_byzantine must be a bool")
            nnz = _integer(message["nnz"], "nnz")
            message_encoding = message.get("encoding", self.encoding)
            bits = payload_bits_from_support(
                self.dimension, nnz, self.value_bits, self.index_bits,
                message_encoding)
            total += bits
            if is_byzantine:
                byzantine += bits
            else:
                honest += bits
            sparse = nnz * (self.value_bits + self.index_bits)
            dense = self.dimension * self.value_bits
            chosen = message_encoding
            if chosen == "adaptive":
                chosen = "sparse" if sparse <= dense else "dense"
            details.append(dict(client_id=client_id, nnz=nnz,
                                is_byzantine=is_byzantine,
                                upload_payload_bits=bits,
                                payload_encoding=chosen,
                                payload_kind=message.get("payload_kind", "training_upload")))
        return dict(total_bits=total, honest_bits=honest,
                    byzantine_bits=byzantine, active_clients=len(seen)), details

    def record_initialization(self, messages, download_bits=0):
        """Save initialization separately; it does not modify B_T."""
        if self.initialization is not None or self.round != 0:
            raise ValueError("Initialization can be recorded only once before round 1")
        initialization_messages = []
        for message in messages:
            item = dict(message)
            if item.get("payload_kind") == "dense_initial_gradient":
                item["encoding"] = "dense"
            initialization_messages.append(item)
        summary, details = self._count_messages(initialization_messages)
        self.initialization = dict(
            initialization_upload_total_bits=summary["total_bits"],
            initialization_upload_honest_bits=summary["honest_bits"],
            initialization_upload_byzantine_bits=summary["byzantine_bits"],
            initialization_download_bits=_integer(download_bits, "download_bits"),
            initialization_messages=details,
            included_in_B_T=False)
        return dict(self.initialization)

    def record_round(self, round_number, messages):
        round_number = _integer(round_number, "round_number", 1)
        if round_number != self.round + 1:
            raise ValueError("Every training round must be recorded exactly once in order")
        summary, details = self._count_messages(messages)
        self.round = round_number
        self.total_bits += summary["total_bits"]
        self.honest_bits += summary["honest_bits"]
        self.byzantine_bits += summary["byzantine_bits"]
        self.last_round, self.last_messages = summary, details
        return self.snapshot()

    add_round = record_round

    def snapshot(self):
        return dict(
            communication_round=self.round,
            communication_active_clients=self.last_round["active_clients"],
            communication_round_total_bits=self.last_round["total_bits"],
            communication_round_honest_bits=self.last_round["honest_bits"],
            communication_round_byzantine_bits=self.last_round["byzantine_bits"],
            communication_cumulative_total_bits=self.total_bits,
            communication_cumulative_honest_bits=self.honest_bits,
            communication_cumulative_byzantine_bits=self.byzantine_bits,
            communication_B_T_bits=self.total_bits / self.n,
            communication_B_T_honest_bits=self.honest_bits / self.n,
            communication_B_T_byzantine_bits=self.byzantine_bits / self.n,
            communication_normalization_n=self.n)


TARGET_METRICS = (
    "communication_B_T_bits", "communication_cumulative_total_bits",
    "wall_seconds", "algorithm_seconds", "bn_calibration_seconds", "test_seconds",
)


class FirstObservedTargets:
    """First observed test accuracy >= each target; no interpolation.

    Missing targets remain right-censored. A target reached at round zero has
    B_0 = 0, while its elapsed initialization/evaluation time is still recorded.
    When available, accuracy_observed_wall_seconds is used for the target's
    wall_seconds: it ends immediately after calibration/test, before the later
    train-objective evaluation. Older metric rows fall back to wall_seconds.
    """

    def __init__(self, targets):
        parsed = []
        for value in targets:
            target = float(value)
            if not math.isfinite(target) or not 0 <= target <= 1:
                raise ValueError("Accuracy targets must be finite fractions in [0, 1]")
            if target in parsed:
                raise ValueError("Accuracy targets must be distinct")
            parsed.append(target)
        self.targets = sorted(parsed)
        self.hits = {}
        self.previous = None

    def observe(self, row):
        round_number = _integer(row["round"], "round")
        accuracy = float(row["test_accuracy"])
        if not math.isfinite(accuracy) or not 0 <= accuracy <= 1:
            raise ValueError("test_accuracy must be a fraction in [0, 1]")
        if self.previous is not None and round_number <= self.previous["round"]:
            raise ValueError("Target observations must have increasing rounds")
        numbers = {}
        for name in TARGET_METRICS:
            value = row.get(name)
            if name == "wall_seconds":
                observed = row.get("accuracy_observed_wall_seconds")
                if observed is not None and observed != "":
                    value = observed
            if value is None or value == "":
                if name in ("communication_B_T_bits", "wall_seconds") and self.targets:
                    raise ValueError("Targets require " + name)
                numbers[name] = None
            else:
                number = float(value)
                if not math.isfinite(number) or number < 0:
                    raise ValueError(name + " must be finite and nonnegative")
                numbers[name] = number
        current = dict(round=round_number, test_accuracy=accuracy, **numbers)
        new_hits = []
        for target in self.targets:
            if target not in self.hits and accuracy >= target:
                hit = dict(target_accuracy=target, reached=True, right_censored=False,
                           first_observed_round=round_number,
                           observed_test_accuracy=accuracy,
                           previous_evaluation_round=(None if self.previous is None
                                                      else self.previous["round"]),
                           previous_test_accuracy=(None if self.previous is None
                                                   else self.previous["test_accuracy"]),
                           **numbers)
                self.hits[target] = hit
                new_hits.append(dict(hit))
        self.previous = current
        return new_hits

    def records(self):
        records = []
        for target in self.targets:
            if target in self.hits:
                record = dict(self.hits[target])
            else:
                record = dict(target_accuracy=target, reached=False, right_censored=True,
                              first_observed_round=None, observed_test_accuracy=None,
                              previous_evaluation_round=None, previous_test_accuracy=None,
                              **{name: None for name in TARGET_METRICS})
            record["last_evaluated_round"] = None if self.previous is None else self.previous["round"]
            record["last_test_accuracy"] = None if self.previous is None else self.previous["test_accuracy"]
            records.append(record)
        return records
