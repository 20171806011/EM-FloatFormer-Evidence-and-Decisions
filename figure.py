"""Draw the exact risk curves, with an explicit vertex at the MAP threshold."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from experiment import A, B, C, D, E


ROOT = Path(__file__).resolve().parent
a, b, c, d, e = map(float, (A, B, C, D, E))
THRESHOLD = (a - b) * (1 - d) / (4 * (b * c - a * e) + a - b)
FIRST_NLL = -a * math.log(a) - 3 * b * math.log(b)


def conditional_entropy(fresh, copy):
    """Fix y=0 by symmetry; the three possible conflicts contribute equally."""
    entropy = 0.0
    for z, multiplicity in ((0, 1), (1, 3)):
        joint = []
        for truth in range(4):
            old_prob = a if truth == 0 else b
            likelihood = copy * (z == 0) + (1 - fresh - copy) / 4 + fresh * (c if z == truth else e)
            joint.append(old_prob * likelihood)
        z_prob = sum(joint)
        entropy -= multiplicity * sum(p * math.log(p / z_prob) for p in joint if p > 0)
    return entropy


FRESH_NLL = conditional_entropy(1.0, 0.0)


def curves(f):
    unrelated = 1 - d - f
    conflict_margin = b * (f * c + unrelated / 4) - a * (f * e + unrelated / 4)
    return {
        "first_only": (a, FIRST_NLL),
        "hidden_source_bayes": (a + 3 * max(0.0, conflict_margin), conditional_entropy(f, d)),
        "observed_source_bayes": (a + f * (c - a), (1 - f) * FIRST_NLL + f * FRESH_NLL),
    }


def draw(output_dir):
    evidence = json.loads((ROOT / "results" / "exact.json").read_text(encoding="utf-8"))
    for row in evidence["rows"]:
        for key, (acc, nll) in curves(row["source_probabilities"]["fresh"]).items():
            if not (math.isclose(acc, row[key]["top1_accuracy"], abs_tol=1e-12)
                    and math.isclose(nll, row[key]["log_loss_nats"], abs_tol=1e-12)):
                raise ValueError(f"Analytic figure curve disagrees with enumeration for {key}")

    grid = [i * THRESHOLD / 180 for i in range(181)]
    grid += [THRESHOLD + i * (1 - d - THRESHOLD) / 60 for i in range(1, 61)]
    values = [curves(f) for f in grid]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8.1,
                         "axes.titlesize": 8.7, "xtick.labelsize": 7.3, "ytick.labelsize": 7.3,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.6, "pdf.fonttype": 42, "savefig.facecolor": "white"})
    fig, axes = plt.subplots(1, 2, figsize=(6.55, 2.65))
    fig.subplots_adjust(left=0.092, right=0.982, top=0.76, bottom=0.22, wspace=0.37)
    # Plot the dotted baseline last: blue remains visible between the dots on the plateau.
    styles = {
        "observed_source_bayes": dict(label="Origin known", color="#B95311", ls=(0, (5, 2)), lw=1.65),
        "hidden_source_bayes": dict(label="Origin hidden", color="#0069A3", ls="-", lw=1.9),
        "first_only": dict(label="First read only", color="#303030", ls=(0, (1.2, 2.3)), lw=1.5),
    }
    threshold_style = dict(color="#6D7277", lw=0.85, ls=(0, (3, 2)))
    for index, ax in enumerate(axes):
        ax.axvline(THRESHOLD, zorder=0.9, **threshold_style)
        for key, style in styles.items():
            factor = 100 if index == 0 else 1
            ax.plot(grid, [row[key][index] * factor for row in values], **style)
        ax.set_xlim(-0.014, 0.764)
        ax.set_xticks([0, 0.25, 0.5, 0.75], ["0", "0.25", "0.50", "0.75"])
        ax.set_xlabel("Fresh-read probability $f$", labelpad=3)
        ax.tick_params(length=2.7, width=0.55, pad=2)
        ax.grid(axis="y", color="#DDE0E2", lw=0.55)
        ax.set_axisbelow(True)
    axes[0].set(title="(a)  Classification", ylabel="Top-1 accuracy (%)", ylim=(68.7, 82.6), yticks=[70, 74, 78, 82])
    axes[1].set(title="(b)  Probability forecasting", ylabel="Log loss (nats)", ylim=(0.532, 0.975), yticks=[0.55, 0.65, 0.75, 0.85, 0.95])
    handles = [Line2D([], [], **styles[k]) for k in ("first_only", "hidden_source_bayes", "observed_source_bayes")]
    handles.append(Line2D([], [], label="$f_*=9/16$", **threshold_style))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.99), ncol=4,
               frameon=False, fontsize=7.6, handlelength=2.2, columnspacing=1.5, handletextpad=0.5)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "origin.pdf", metadata={"Title": "Receiver decisions with uncertain source", "CreationDate": None})
    fig.savefig(output_dir / "origin.png", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    draw(parser.parse_args().output_dir)
