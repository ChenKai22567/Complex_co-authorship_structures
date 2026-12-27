"""Annual node and edge growth with cumulative counts in the insets."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANELS = {
    "nodes": ("network_evolution_stats_confirmed1.csv", "new_nodes", 1.5, 2.1, "network_node_growth.jpg"),
    "edges": ("network_evolution_stats_fixed2.csv", "new_edges_unique", 1.6, 1.8, "network_edge_growth.jpg"),
}
STYLES = {
    "S2": dict(marker="s", color="#888888", ls="-", label="Overall"),
    "S5-S2": dict(marker="o", color="#0172be", ls="-", label="Active", mfc="white"),
    "S5-S3-S2": dict(marker="^", color="#ed7d2f", ls="--", label="Backbone"),
}


def plot(kind):
    filename, series, left_mult, right_mult, name = PANELS[kind]
    df = pd.read_csv(ROOT / "data" / filename)
    # The last calendar year of the collection is incomplete.
    df = df[(df.method == "newman") & df.year_end.between(2006, 2024)]
    color = "#444444"
    orange = STYLES["S5-S3-S2"]["color"]
    font = "Arial" if any(f.name == "Arial" for f in fontManager.ttflist) else "DejaVu Sans"
    plt.rcParams.update({"font.family": font, "font.size": 11, "text.color": color,
                         "axes.labelcolor": color, "axes.edgecolor": color,
                         "xtick.color": color, "ytick.color": color})
    fig = plt.figure(figsize=(4.2, 3.34), dpi=600)
    left = fig.add_axes([0.205, 0.220848, 0.6191, 0.707526])
    right = left.twinx()
    inset = left.inset_axes([.18, .60, .34, .35])
    inset.patch.set_alpha(.9)
    handles = []
    for pipe, style in STYLES.items():
        data = df[df.pipeline == pipe].sort_values("year_end")
        if data.year_end.tolist() != list(range(2006, 2025)):
            raise ValueError(f"Expected one {pipe} observation per complete year")
        ax = right if pipe == "S5-S3-S2" else left
        ax.plot(data.year_end, data[series], lw=1.2, ms=3.6, **style)
        inset.plot(data.year_end, data["cumulative_" + kind], lw=.8, ms=2.1, **style)
        handles.append(plt.Line2D([], [], lw=1.4, ms=5.5, mew=1.1, **style))
    left.set_xlim(2005.5, 2024.5)
    left.set_xticks(range(2008, 2025, 4))
    left.set_xlabel("Year", fontsize=13, labelpad=5)
    plt.setp(left.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    left.set_ylabel(f"New {kind} (overall & active)", fontsize=13, labelpad=5)
    right.set_ylabel(f"New {kind} (backbone)", fontsize=13, labelpad=5, color=orange,
                     rotation=270, va="bottom")
    left.set_ylim(0, left_mult * df.loc[df.pipeline == "S2", series].max())
    right.set_ylim(0, right_mult * df.loc[df.pipeline == "S5-S3-S2", series].max())
    left.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    for ax in (left, right):
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.tick_params(which="both", direction="in", labelsize=11)
    right.tick_params(axis="y", colors=orange)
    for side in ("top", "bottom", "left"):
        right.spines[side].set_visible(False)
    right.spines["right"].set(color=orange, linewidth=1)
    left.legend(handles=handles, loc="upper right", frameon=False, fontsize=11,
                handlelength=1.5, handletextpad=.4, borderpad=.3, bbox_to_anchor=(.98, .98))
    inset.set_yscale("log")
    inset.set_ylabel("Cumulative " + kind, fontsize=9, labelpad=1)
    inset.tick_params(which="both", direction="in", width=.4, length=2, labelsize=8)
    inset.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=3))
    output = ROOT / "figures" / name
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=600, pil_kwargs={"quality": 97, "subsampling": 0})
    plt.close(fig)


if __name__ == "__main__":
    for kind in PANELS:
        plot(kind)
