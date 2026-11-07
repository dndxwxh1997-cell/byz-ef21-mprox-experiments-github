"""Redraw the verified CNN ablations in the requested compact 2 x 4 layout.

Reads saved observations only. Outputs must go into a new directory.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np

import plot_cnn_ablation_grid as original


LABELS = {
    "full": "Byz-EF21-MPROX",
    "polyak": "Polyak",
    "subgradient": "L1 subgradient",
    "no_ef21": "w/o EF21",
}


def redraw(input_path, output_path, style_path=None, dpi=300):
    loaded = original.load_grid(input_path)
    data = original._arrays(loaded, "metrics", ["test_accuracy"])["test_accuracy"]
    if data.shape != (8, 4, 5, 101):
        raise ValueError("Expected all 8 x 4 x 5 x 101 original accuracy observations")
    exported = loaded["path"].parent / "figures_and_exports" / "curve_arrays.npz"
    with np.load(str(exported), allow_pickle=False) as saved:
        if not np.array_equal(data, saved["metrics__test_accuracy"]):
            raise ValueError("Raw accuracy differs from the original exported arrays")

    source_hashes = {str(loaded["path"]): original.sha256(loaded["path"])}
    source_hashes[str(exported)] = original.sha256(exported)
    for group in loaded["groups"]:
        source_hashes[group["result_file"]] = group["result_sha256"]
    # Also protect the earlier figures and CSVs while creating a separate redraw.
    for path in (loaded["path"].parent / "figures_and_exports").iterdir():
        if path.is_file():
            source_hashes[str(path)] = original.sha256(path)

    style = original.read_style(style_path)
    for variant in original.ORDER:
        style["variants"][variant].setdefault("label", LABELS[variant])
    out = Path(output_path).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Output directory must be new or empty: " + str(out))
    out.mkdir(parents=True, exist_ok=True)
    rounds = np.asarray(loaded["rounds"], dtype=np.int64)
    mean = data.mean(axis=2)
    sd = data.std(axis=2, ddof=1)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12,
        "font.weight": "bold", "axes.labelweight": "bold",
        "axes.titleweight": "bold", "axes.titlesize": 14,
        "axes.labelsize": 14, "xtick.labelsize": 13,
        "ytick.labelsize": 13, "axes.linewidth": 0.8,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 5.5))
    fig.subplots_adjust(left=0.065, right=0.975, bottom=0.22, top=0.92,
                        wspace=0.29, hspace=0.55)
    handles = []
    for gi, (ax, group) in enumerate(zip(axes.flat, loaded["groups"])):
        for vi, variant in enumerate(original.ORDER):
            values = style["variants"][variant]
            ax.fill_between(rounds, mean[gi, vi] - sd[gi, vi],
                            mean[gi, vi] + sd[gi, vi],
                            color=values["color"], alpha=style["shade_alpha"],
                            linewidth=0, zorder=1)
            line, = ax.plot(rounds, mean[gi, vi],
                            color=values["color"], linestyle=values["linestyle"],
                            linewidth=values["linewidth"], label=values["label"],
                            zorder=2)
            if gi == 0:
                handles.append(line)
        attack = group["attack"]
        ax.set_title("{} | {}".format(group["aggregator"], attack), pad=3)
        ax.set_xlim(0, int(rounds[-1]))
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 250, 500, 750, 1000])
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.tick_params(axis="both", length=3, width=0.8, pad=2)
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontweight("bold")
            tick.set_fontsize(13)
        ax.grid(True, color="#dddddd", linewidth=0.5, alpha=0.45)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color("#666666")
        if gi % 4 == 0:
            ax.set_ylabel("Test Accuraty", labelpad=2)
        if gi >= 4:
            ax.set_xlabel("round", labelpad=2)
    legend = fig.legend(handles=handles, loc="lower center",
                        bbox_to_anchor=(0.5, 0.025), ncol=4,
                        frameon=False, handlelength=2.4, handletextpad=0.65,
                        columnspacing=2.1, prop={"weight": "bold", "size": 12})

    # Check the actual rendered text and legend extents before exporting.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    checked_text = []
    for ax in axes.flat:
        checked_text.extend([ax.title, ax.xaxis.label, ax.yaxis.label])
        checked_text.extend(ax.get_xticklabels() + ax.get_yticklabels())
    checked_text.extend(legend.get_texts())
    for text in checked_text:
        if not text.get_text():
            continue
        extent = text.get_window_extent(renderer)
        if (extent.x0 < bounds.x0 - 0.5 or extent.x1 > bounds.x1 + 0.5
                or extent.y0 < bounds.y0 - 0.5 or extent.y1 > bounds.y1 + 0.5):
            raise ValueError("Text would be clipped: " + text.get_text())
        if text.get_fontweight() != "bold":
            raise ValueError("A visible label is not bold: " + text.get_text())
    legend_extent = legend.get_window_extent(renderer)
    xlabel_floor = min(ax.xaxis.label.get_window_extent(renderer).y0 for ax in axes[1])
    if legend_extent.y1 >= xlabel_floor - 3:
        raise ValueError("Bottom legend overlaps the round labels")
    stem = "cnn_ablation_accuracy_reference_bold"
    for extension in ("png", "pdf", "svg"):
        fig.savefig(str(out / (stem + "." + extension)), dpi=dpi, facecolor="white")
    plt.close(fig)

    original._write_csv(out / "accuracy_mean_sd.csv",
                        ["aggregator", "attack", "variant", "communication_round",
                         "test_accuracy_mean", "test_accuracy_sd", "n_seeds"],
                        ([group["aggregator"], group["attack"], variant, int(t),
                          mean[gi, vi, ti], sd[gi, vi, ti], len(loaded["seeds"])]
                         for gi, group in enumerate(loaded["groups"])
                         for vi, variant in enumerate(original.ORDER)
                         for ti, t in enumerate(rounds)))
    np.savez_compressed(str(out / "accuracy_curves.npz"),
                        accuracy=data, mean=mean, sd=sd, communication_round=rounds,
                        seed=np.asarray(loaded["seeds"], dtype=np.int64),
                        group=np.asarray([g["id"] for g in loaded["groups"]]),
                        variant=np.asarray(original.ORDER))
    (out / "plot_style.json").write_text(json.dumps(style, indent=2) + "\n", encoding="utf-8")
    if any(original.sha256(Path(path)) != digest for path, digest in source_hashes.items()):
        raise ValueError("An original input or figure changed during redraw")
    provenance = dict(
        schema="cnn_ablation_reference_redraw_v1", input=str(loaded["path"]),
        sources_sha256=source_hashes,
        redraw_script_sha256=original.sha256(Path(__file__).resolve()),
        source_reader_sha256=original.sha256(Path(original.__file__).resolve()),
        shape=list(data.shape), raw_observations=int(data.size),
        mean_sd_rows=int(mean.size), sample_sd_ddof=1,
        smoothing=False, interpolation=False, training_performed=False,
        original_accuracy_arrays_exactly_equal=True, original_files_unchanged=True,
        xlabel="round", xlabel_rows=[1], ylabel="Test Accuraty",
        font_weight="bold", tick_label_font_weight="bold", tick_label_font_size=13,
        legend_location="bottom", accuracy_units="fraction [0,1]",
        lf_definition="Original message proxy: negative honest-upload mean; labels unchanged",
        figure_size_inches=[13.5, 5.5], png_dpi=dpi,
        outputs_sha256={path.name: original.sha256(path) for path in out.iterdir() if path.is_file()},
    )
    (out / "redraw_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "raw_observations": int(data.size),
                      "layout_checks": "passed", "original_data": "unchanged"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--style", type=Path)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    redraw(args.input, args.out, args.style, args.dpi)
