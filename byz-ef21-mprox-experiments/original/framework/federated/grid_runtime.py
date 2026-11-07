"""Store sampled-output history on CPU without changing a training update.

The original CNN experiment retains every iterate on its training device.  Each
new grid learner is constructed by exactly the same variant factory; only its
already initialized ``x_history`` container is replaced.  Iterates remain exact
detached copies.  The existing runner moves a sampled iterate back to the model
device through ``vec_to_params`` as usual.
"""

from train_cnn_component_ablation import learner_class as _original_learner_class


class CPUHistory(list):
    """A list whose appended tensor snapshots are independent CPU copies."""

    def __init__(self, snapshots=()):
        super().__init__()
        for snapshot in snapshots:
            self.append(snapshot)

    def append(self, snapshot):
        super().append(snapshot.detach().cpu().clone())


def make_cpu_history_learner(variant, *args, **kwargs):
    """Construct an original variant, then relocate only stored history."""
    learner = _original_learner_class(variant)(*args, **kwargs)
    learner.server_config["x_history"] = CPUHistory(learner.server_config["x_history"])
    return learner


def cpu_history_learner_class(variant):
    """Return a constructor compatible with the original ``learner_class``.

    The original factory is bound above before any scoped runtime injection, so
    installing this function in a separate grid runner cannot call itself.
    """
    def construct(*args, **kwargs):
        return make_cpu_history_learner(variant, *args, **kwargs)

    return construct
