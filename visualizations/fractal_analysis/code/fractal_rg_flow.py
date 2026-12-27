"""Unlettered Figure 4b. The model and selection rules are shared with stage 06."""
import argparse
import importlib
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1] / "reproducibility/code/06_fractal_analysis"))
rg = importlib.import_module("03_fractal_rg_flow")


def inset(ax, initial, contracted):
    """Unit bins for G0 and logarithmic bins for G3, as in the paper."""
    inner = ax.inset_axes([.60, .60, .35, .35])
    inner.patch.set_alpha(.85)
    degree, count = np.unique(initial[initial > 0], return_counts=True)
    inner.loglog(degree, count / count.sum(), ".", color="#808080", alpha=.2,
                 ms=3, label="$G_0$", zorder=1)
    k = contracted[contracted > 0]
    edges = [k.min()]
    while edges[-1] < k.max():
        edges.append(edges[-1] * 1.2589)
    edges = np.array(edges)
    count, _ = np.histogram(k, bins=edges)
    centers = np.sqrt(edges[:-1] * edges[1:])
    density = count / (len(k) * np.diff(edges))
    keep = count > 0
    inner.loglog(centers[keep], density[keep], "^", mfc="#ed7d2f", mec="w",
                 ms=4.5, mew=.8, label="$G_{l_B=3}$", zorder=2)
    inner.set_xlabel("$k$", fontsize=9, labelpad=1)
    inner.set_ylabel("$P(k)$", fontsize=9, labelpad=1)
    inner.tick_params(which="both", direction="in", labelsize=8, width=.4, length=2)
    inner.tick_params(which="minor", length=0)
    inner.legend(fontsize=6, frameon=False, loc="upper right", handlelength=1,
                 labelspacing=.2, borderpad=.1)


def plot(source, output):
    data = rg.load(source)
    points, stats = rg.fit(data)
    ref, lam, r2 = stats["z_star"], stats["lambda_hat"], stats["R2_z_contractions"]
    # The graph shows z_b, not its excess. Evaluate the nonlinear curve directly.
    x = np.geomspace(1., points.loc[points.role == "fit", "x_b"].max(), 501)
    y = ref + (stats["z_in"] - ref) * x**lam
    color = "#444444"
    font = "Arial" if any(f.name == "Arial" for f in fontManager.ttflist) else "DejaVu Sans"
    plt.rcParams.update({"font.family": font, "font.size": 11, "text.color": color,
                         "axes.labelcolor": color, "axes.edgecolor": color,
                         "xtick.color": color, "ytick.color": color, "path.simplify": False})
    fig = plt.figure(figsize=(4.2, 3.34), dpi=600)
    ax = fig.add_axes([.205, .220848, .6191, .707526])
    ax.loglog(points.x_b, points.z_b, "o", mfc="none", mec="#1f77b4",
              mew=1.5, ms=6, label=r"Data ($z_b$)", zorder=10)
    ax.loglog(x, y, "--", color="#ff7f0e", lw=1.5, alpha=.8,
              label=rf"RG fit ($R^2={r2:.2f}$)")
    ax.set_xlabel(r"$x_b \equiv N_0 / N_b$", fontsize=13, labelpad=5)
    ax.set_ylabel(r"Renormalized degree $z_b$", fontsize=13, labelpad=8)
    ax.tick_params(which="both", direction="in", labelsize=11)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi * 1.2)
    label = "Fractal" if lam < 0 else "RG exponent"
    ax.text(.04, .20, rf"{label} ($\hat{{\lambda}}={lam:.2f}$)",
            transform=ax.transAxes, fontsize=9, va="bottom")
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    inset(ax, data["k0_raw"], data["k3_raw"])
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=600, pil_kwargs={"quality": 97, "subsampling": 0})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=rg.PAPER)
    parser.add_argument("--output", type=Path, default=ROOT / "figures/fractal_rg_flow.jpg")
    args = parser.parse_args()
    plot(args.archive, args.output)
