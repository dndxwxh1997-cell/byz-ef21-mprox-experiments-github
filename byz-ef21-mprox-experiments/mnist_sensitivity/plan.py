"""The approved fixed 12-configuration / 36-run sensitivity design.

Only Python data structures are constructed here; no data or models are loaded.
The four non-heterogeneity studies share the exact same reference run.
"""

import copy


SEEDS = [42, 43, 44]
BASE_SETTINGS = dict(n_clients=20, n_byzantine=9, batch_size=10,
                     gamma=0.01, beta=0.1, l1_lambda=1e-4,
                     compress_ratio=0.1, partition_kind="legacy_iid",
                     dirichlet_alpha=None, partition_key="legacy")


def build_plan():
    configurations = []

    def add(identifier, **changes):
        settings = dict(BASE_SETTINGS, **changes)
        configurations.append(dict(id=identifier, settings=settings))

    add("reference")
    add("f0", n_byzantine=0)
    add("f5", n_byzantine=5)
    add("c005", compress_ratio=0.05)
    add("c020", compress_ratio=0.20)
    add("l00001", l1_lambda=1e-5)
    add("l001", l1_lambda=1e-3)
    add("b5", batch_size=5)
    add("b50", batch_size=50)
    add("h_iid", partition_kind="balanced_iid", partition_key="balanced_iid")
    add("h_d1", partition_kind="balanced_dirichlet", dirichlet_alpha=1.0,
        partition_key="dirichlet_1")
    add("h_d01", partition_kind="balanced_dirichlet", dirichlet_alpha=0.1,
        partition_key="dirichlet_01")

    def point(label, value, identifier):
        return dict(label=label, value=value, config_id=identifier)

    studies = [
        dict(id="byzantine_ratio", label="Byzantine ratio", parameter="n_byzantine",
             xscale="linear", points=[point("0%", 0.0, "f0"),
                                      point("25%", 0.25, "f5"),
                                      point("45%", 0.45, "reference")]),
        dict(id="compression_ratio", label="Compression ratio", parameter="compress_ratio",
             xscale="linear", points=[point("5%", 0.05, "c005"),
                                      point("10%", 0.10, "reference"),
                                      point("20%", 0.20, "c020")]),
        dict(id="regularization", label="Regularization strength", parameter="l1_lambda",
             xscale="log", points=[point("1e-5", 1e-5, "l00001"),
                                   point("1e-4", 1e-4, "reference"),
                                   point("1e-3", 1e-3, "l001")]),
        dict(id="batch_size", label="Mini-batch size", parameter="batch_size",
             xscale="linear", points=[point("5", 5, "b5"),
                                      point("10", 10, "reference"),
                                      point("50", 50, "b50")]),
        dict(id="heterogeneity", label="Heterogeneity level", parameter="dirichlet_alpha",
             xscale="categorical", points=[point("IID", "IID", "h_iid"),
                                           point("alpha=1", 1.0, "h_d1"),
                                           point("alpha=0.1", 0.1, "h_d01")]),
    ]
    return copy.deepcopy(configurations), copy.deepcopy(studies)
