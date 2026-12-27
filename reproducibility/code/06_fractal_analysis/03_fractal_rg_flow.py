"""Fit the connected-reference RG model in Supplementary Methods S3.

Use archived contractions by default. With --records CSV, visit nodes of
equal degree in input order.
"""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "visualizations/fractal_analysis/data/rg_flow_data.npz"
OUT = ROOT / "reproducibility/results/06_fractal_analysis/fractal_rg_flow"


def active_graph(records):
    import networkx as nx

    df = pd.read_csv(records, dtype=str, encoding="utf-8-sig")
    year = next((c for c in df if "year" in c.lower() or c.lower() == "py"), None)
    if year:
        df = df[pd.to_numeric(df[year], errors="coerce").between(2006, 2025)]
    df = df.dropna(subset=["author_id", "paper_id"]).drop_duplicates(["paper_id", "author_id"])
    active = set(df.author_id.value_counts().loc[lambda n: n >= 2].index)
    graph = nx.Graph()
    for _, authors in df[df.author_id.isin(active)].groupby("paper_id", sort=False).author_id:
        graph.add_edges_from(combinations(authors, 2))
    largest = max(nx.connected_components(graph), key=len)
    graph.remove_nodes_from([v for v in graph if v not in largest])
    return graph


def contractions(graph):
    """Contract each radius on G. Parallel edges and within-box loops disappear."""
    import networkx as nx

    centers = sorted(graph, key=graph.degree.__getitem__, reverse=True)
    edges = list(graph.edges())
    rows = []
    k3 = None
    for radius in range(len(graph)):
        box = {}
        count = 0
        for v in centers:
            if v in box:
                continue
            for w in nx.single_source_shortest_path_length(graph, v, cutoff=radius):
                box.setdefault(w, count)
            count += 1
        if count < 2:
            break
        quotient = {(min(i, j), max(i, j)) for u, v in edges
                    if (i := box[u]) != (j := box[v])}
        if radius == 1:
            degree = Counter(i for uv in quotient for i in uv)
            k3 = np.array([degree[i] for i in range(count)])
        for b in ([2] if radius == 0 else [2 * radius + 1, 2 * radius + 2]):
            rows.append((b, count, len(quotient)))
    if k3 is None:
        raise ValueError("Graph collapses at the first contraction")
    b, n, m = np.array(rows).T
    return dict(b=b, rg_x=len(graph) / n, rg_y=2 * m / n,
                k0_raw=np.array([d for _, d in graph.degree()]), k3_raw=k3)


def load(path=PAPER):
    with np.load(path, allow_pickle=False) as raw:
        # v0.1.0 stored obsolete regression fields, which are deliberately ignored.
        data = {k: raw[k] for k in ("rg_x", "rg_y", "k0_raw", "k3_raw")}
        data["b"] = raw["b"] if "b" in raw else np.arange(2, 2 + len(data["rg_x"]))
        return data


def fit(data):
    """Use each distinct (x_b, z_b) once. Estimate in mean-degree units."""
    n0 = len(data["k0_raw"])
    x, z = data["rg_x"], data["rg_y"]
    n = np.rint(n0 / x).astype(np.int64)
    m = np.rint(n * z / 2).astype(np.int64)
    np.testing.assert_allclose(n0 / n, x, rtol=1e-12)
    np.testing.assert_allclose(2 * m / n, z, rtol=1e-12)
    if (n[0] != n0 or n[1] != len(data["k3_raw"]) or
            2*m[0] != data["k0_raw"].sum() or 2*m[1] != data["k3_raw"].sum() or
            np.any(n < 2) or np.any(m < n - 1)):
        raise ValueError("The degree sequences and connected quotients must agree")
    points = pd.DataFrame(dict(b=data["b"], N_b=n, m_b=m, x_b=x, z_b=z))
    points = points.drop_duplicates(["N_b", "m_b"]).reset_index(drop=True)
    # z_b > 2 - 2/N0, tested before rounding. A tree quotient fails this test.
    anchor = points.N_b == n0
    eligible = points.m_b * n0 > (n0 - 1) * points.N_b
    used = eligible & ~anchor
    xx, yy = points.loc[used, ["x_b", "z_b"]].to_numpy().T
    z_in, lower = float(z[0]), 2 - 2/n0
    if len(xx) < 3 or z_in <= lower or np.ptp(yy) == 0:
        raise ValueError("Insufficient distinct contractions with positive excess")

    def residual(p):
        ref, exponent = p
        return ref + (z_in - ref) * xx**exponent - yy

    def jacobian(p):
        ref, exponent = p
        f = xx**exponent
        return np.column_stack((1 - f, (z_in - ref) * f * np.log(xx)))

    result = least_squares(residual, [(lower + z_in) / 2, 0.], jac=jacobian,
                           bounds=([lower, -np.inf], [z_in, 1.]),
                           ftol=1e-14, xtol=1e-14, gtol=1e-13, max_nfev=5000)
    ref, exponent = result.x
    if not result.success or np.isclose(ref, z_in) or np.any(yy <= ref):
        raise ValueError("The positive-excess fit is not identified for this input")
    r2 = 1 - result.fun @ result.fun / np.sum((yy - yy.mean())**2)
    points["role"] = np.select([anchor, used], ["anchor", "fit"], default="display only")
    points["fitted_z"] = np.nan
    points.loc[anchor, "fitted_z"] = z_in
    points.loc[used, "fitted_z"] = yy + result.fun
    stats = dict(N0=n0, z_in=z_in, lower_bound=lower, z_star=ref,
                 lower_bound_active=bool(abs(ref - lower) < 1e-8),
                 lambda_hat=exponent, R2_z_contractions=r2,
                 fitted_b=points.loc[used, "b"].tolist(),
                 omitted_b=points.loc[~eligible, "b"].tolist())
    return points, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--records", type=Path, help="author_disambiguation_records.csv")
    source.add_argument("--archive", type=Path, default=PAPER)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or (OUT / "rebuilt" if args.records else OUT)
    data = contractions(active_graph(args.records)) if args.records else load(args.archive)
    points, stats = fit(data)
    out.mkdir(parents=True, exist_ok=True)
    if args.records:
        np.savez_compressed(out / "rg_flow_data.npz", **data)
    points.to_csv(out / "points.csv", index=False)
    text = json.dumps(stats, indent=2)
    (out / "fit.json").write_text(text + "\n", encoding="utf8")
    print(text)
