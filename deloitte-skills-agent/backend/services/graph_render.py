"""Render the skill-similarity graph (the structure Graph RAG clusters on) to a PNG.

Nodes = skills, edges = pairs with cosine >= threshold, node colour = community.
The image is regenerated whenever the threshold changes so it always matches the
current clustering shown in the workbook.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.cm as cm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from agents.normalize import _cosine_matrix  # noqa: E402

DELOITTE_INK = "#000000"
DELOITTE_GREEN = "#86BC25"


def render_graph_png(skills: list[str], vectors: np.ndarray,
                     communities: list[list[int]], threshold: float, path: str) -> None:
    import networkx as nx

    n = len(skills)
    sim = _cosine_matrix(vectors)
    g = nx.Graph()
    g.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] >= threshold:
                g.add_edge(i, j, weight=float(sim[i, j]))

    comm_of = [0] * n
    for ci, c in enumerate(communities):
        for idx in c:
            if 0 <= idx < n:
                comm_of[idx] = ci
    n_comm = max(len(communities), 1)
    palette = cm.get_cmap("tab20", max(n_comm, 1))
    colors = [palette(comm_of[i] % palette.N) for i in range(n)]

    # node size scales with degree so hubs stand out
    deg = dict(g.degree())
    sizes = [120 + 40 * deg.get(i, 0) for i in range(n)]

    k = 1.8 / np.sqrt(n) if n else 1.0
    pos = nx.spring_layout(g, seed=42, k=k, iterations=60)

    fig, ax = plt.subplots(figsize=(11, 8), dpi=130)
    fig.patch.set_facecolor("white")
    if g.number_of_edges():
        nx.draw_networkx_edges(g, pos, alpha=0.12, width=0.7, edge_color=DELOITTE_INK, ax=ax)
    nx.draw_networkx_nodes(g, pos, node_color=colors, node_size=sizes,
                           linewidths=0.6, edgecolors="white", ax=ax)
    # only label when sparse enough to be readable
    if n <= 70:
        nx.draw_networkx_labels(g, pos, {i: skills[i] for i in range(n)},
                                font_size=7, font_color="#222222", ax=ax)

    singletons = sum(1 for c in communities if len(c) == 1)
    ax.set_title(
        f"Skill similarity graph   ·   threshold {threshold:.2f}   ·   "
        f"{n} skills → {n_comm} clusters ({singletons} singletons)",
        fontsize=12, color=DELOITTE_INK, fontweight="bold", pad=14,
    )
    # green accent underline bar
    ax.plot([0.0, 0.12], [1.018, 1.018], transform=ax.transAxes,
            color=DELOITTE_GREEN, lw=3, clip_on=False)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
