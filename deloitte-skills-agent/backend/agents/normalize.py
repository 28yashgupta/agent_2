"""Agent 2 — Skill Normalization via Graph RAG (with skill definitions).

Pipeline:
  1. Define   - the LLM writes a one-line definition for every unique skill.
  2. Embed    - embed "skill: definition" (richer vectors than the name alone).
  3. Graph    - build a similarity graph: an edge joins two skills when their cosine
                similarity >= GRAPH_EDGE_THRESHOLD (edge weight = similarity).
  4. Community- Louvain community detection groups skills that are connected even
                INDIRECTLY (A-B-C chains), which plain pairwise clustering misses.
  5. Name     - the LLM gives each community one canonical skill name.

Returns (mapping{original_lower -> canonical}, clusters[...], definitions{skill->def}).
Falls back to plain greedy clustering if networkx isn't available.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from config import get_settings
from .llm import embed, json_chat

_s = get_settings()

DEFINE_SYSTEM = """For each job-market SKILL, write one concise sentence defining what
the skill is in a professional context (what the person can do / the tool's purpose).
Respond with JSON only:
{ "definitions": [ { "skill": "<exact skill>", "definition": "<one sentence>" } ] }"""

NAMING_SYSTEM = """You are given CLUSTERS of related job-market skills (with a few sample
definitions). Each cluster groups skills that mean the same thing or belong to the same
capability. For each cluster, return ONE clean canonical skill name that best represents
the whole cluster.
- Use the clearest standard industry term; Title Case (keep SQL, AWS, ETL, CI/CD).
- Do not invent meaning beyond the members.
Respond with JSON only, preserving ids:
{ "names": [ { "id": 0, "name": "Canonical Name" } ] }"""


# ---------- step 1: definitions ----------
def _define_batch(chunk: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    user = "\n".join(f"- {s}" for s in chunk)
    try:
        data = json_chat(DEFINE_SYSTEM, user)
        for item in data.get("definitions", []):
            sk = str(item.get("skill", "")).strip()
            df = str(item.get("definition", "")).strip()
            if sk:
                out[sk.lower()] = df
    except Exception:
        pass
    return out


def define_skills(skills: list[str], on_progress=None) -> dict[str, str]:
    batch = _s.NAMING_BATCH
    chunks = [skills[i:i + batch] for i in range(0, len(skills), batch)]
    merged: dict[str, str] = {}
    total = len(chunks)
    done = 0
    if chunks:
        with ThreadPoolExecutor(max_workers=_s.MAX_WORKERS) as ex:
            futures = [ex.submit(_define_batch, c) for c in chunks]
            for fut in as_completed(futures):
                merged.update(fut.result())
                done += 1
                if on_progress:
                    on_progress(done, total)
    return {s: merged.get(s.lower(), "") for s in skills}


# ---------- step 3-4: similarity graph + community detection ----------
def _cosine_matrix(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1e-9
    unit = vectors / norms
    return unit @ unit.T


def _greedy_clusters(skills, sim, threshold) -> list[list[int]]:
    """Fallback: greedy pairwise clustering (direct similarity only)."""
    remaining = set(range(len(skills)))
    clusters = []
    for i in range(len(skills)):
        if i not in remaining:
            continue
        members = [j for j in remaining if sim[i, j] >= threshold]
        if i not in members:
            members.append(i)
        for j in members:
            remaining.discard(j)
        clusters.append(sorted(members))
    return clusters


def graph_communities(skills: list[str], vectors: np.ndarray,
                      threshold: float | None = None,
                      resolution: float | None = None) -> list[list[int]]:
    threshold = _s.GRAPH_EDGE_THRESHOLD if threshold is None else threshold
    resolution = _s.GRAPH_RESOLUTION if resolution is None else resolution
    sim = _cosine_matrix(vectors)
    try:
        import networkx as nx
        from networkx.algorithms.community import louvain_communities
    except Exception:
        return _greedy_clusters(skills, sim, threshold)

    g = nx.Graph()
    g.add_nodes_from(range(len(skills)))
    n = len(skills)
    for i in range(n):
        for j in range(i + 1, n):
            w = float(sim[i, j])
            if w >= threshold:
                g.add_edge(i, j, weight=w)
    comms = louvain_communities(g, weight="weight", resolution=resolution, seed=42)
    return [sorted(c) for c in comms]


# ---------- step 5: name each community ----------
def _name_batch(item: tuple[int, list[list[str]], dict[str, str]]) -> dict[int, str]:
    start, chunk, definitions = item
    lines = []
    for k, members in enumerate(chunk):
        shown = "; ".join(members[:10])
        sample_def = next((definitions.get(m, "") for m in members if definitions.get(m)), "")
        line = f"Cluster {start + k}: {shown}"
        if sample_def:
            line += f"  (e.g. {sample_def})"
        lines.append(line)
    res: dict[int, str] = {}
    try:
        data = json_chat(NAMING_SYSTEM, "\n".join(lines))
        for it in data.get("names", []):
            idx = int(it.get("id", -1))
            nm = str(it.get("name", "")).strip()
            if nm:
                res[idx] = nm
    except Exception:
        pass
    return res


def _name_clusters(clusters_text: list[list[str]], definitions: dict[str, str],
                   on_progress=None) -> list[str]:
    names: list[str | None] = [None] * len(clusters_text)
    batch = _s.NAMING_BATCH
    chunks = [(start, clusters_text[start:start + batch], definitions)
              for start in range(0, len(clusters_text), batch)]
    total = len(chunks)
    done = 0
    if chunks:
        with ThreadPoolExecutor(max_workers=_s.MAX_WORKERS) as ex:
            futures = [ex.submit(_name_batch, ch) for ch in chunks]
            for fut in as_completed(futures):
                for idx, nm in fut.result().items():
                    if 0 <= idx < len(names):
                        names[idx] = nm
                done += 1
                if on_progress:
                    on_progress(done, total)
    for i, members in enumerate(clusters_text):
        if not names[i]:
            names[i] = max(members, key=len) if members else "Unnamed Skill"
    return names  # type: ignore[return-value]


# ---------- orchestrator (split so embeddings can be reused) ----------
def _embed_text(skill: str, definition: str) -> str:
    """Both the skill name AND its definition go into the embedding."""
    skill = skill.strip()
    definition = (definition or "").strip()
    return f"Skill: {skill}. Definition: {definition}" if definition else f"Skill: {skill}."


def _embed_with_progress(texts: list[str], on_progress=None, batch: int = 100) -> np.ndarray:
    out: list[list[float]] = []
    total = max((len(texts) + batch - 1) // batch, 1)
    done = 0
    for i in range(0, len(texts), batch):
        out.extend(embed(texts[i:i + batch]))
        done += 1
        if on_progress:
            on_progress(done, total)
    return np.array(out, dtype=np.float32)


def embed_skills(unique_skills: list[str], on_define=None, on_embed=None
                 ) -> tuple[list[str], dict[str, str], np.ndarray]:
    """Expensive step: define each skill, then embed 'skill + definition'.

    Returns (skills, definitions, vectors). Cache the vectors to re-cluster at
    different thresholds WITHOUT re-embedding. Optional progress callbacks fire as
    definition / embedding batches complete.
    """
    skills = [s for s in unique_skills if s and s.strip()]
    if not skills:
        return [], {}, np.zeros((0, 1), dtype=np.float32)
    definitions = define_skills(skills, on_progress=on_define)
    embed_input = [_embed_text(s, definitions.get(s, "")) for s in skills]
    vectors = _embed_with_progress(embed_input, on_progress=on_embed)
    return skills, definitions, vectors


def cluster_and_name(skills: list[str], vectors: np.ndarray, definitions: dict[str, str],
                     threshold: float | None = None, resolution: float | None = None,
                     on_name=None) -> tuple[dict[str, str], list[dict], list[list[int]]]:
    """Cheap step: graph + community detection + naming. Re-runnable at any threshold."""
    index_clusters = graph_communities(skills, vectors, threshold, resolution)
    clusters_text = [[skills[i] for i in idxs] for idxs in index_clusters]
    names = _name_clusters(clusters_text, definitions, on_progress=on_name)

    mapping: dict[str, str] = {}
    clusters: list[dict] = []
    for members, name in zip(clusters_text, names):
        for m in members:
            mapping[m.lower()] = name
        clusters.append({"name": name, "members": members, "size": len(members)})
    return mapping, clusters, index_clusters


def normalize_skills(unique_skills: list[str]) -> tuple[dict[str, str], list[dict], dict[str, str]]:
    """Convenience: embed then cluster+name at the default threshold."""
    skills, definitions, vectors = embed_skills(unique_skills)
    if not skills:
        return {}, [], {}
    mapping, clusters, _ = cluster_and_name(skills, vectors, definitions)
    return mapping, clusters, definitions
