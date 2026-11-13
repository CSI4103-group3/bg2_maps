"""Study runner: algorithm x connectivity grid over seeded pairs on scoped arenas.

Runs every study entry — any name ``find_path`` accepts (a search algorithm or
the composite ``astar+smoothing``) — at both connectivities on the same seeded
start/goal pairs of each selected arena, repeats each cell ``trials`` times,
and reports mean±stddev of wall time and nodes expanded; path cost is
deterministic and is reported once. Pair outcomes split into ``ok`` (found at
4- and 8-connectivity), ``mixed`` (found at one connectivity only) and
``no_path`` (structural — no algorithm can reach the goal). The results document
goes to ``runs/<title>/results.json`` via the CLI.

Arena scoping (at least one scope, or ``--all``): an explicit ``areas`` list,
tag filters (``tags`` / ``exclude_tags``, combined by intersection), and/or a
stratified random sample (``random_n``) drawn evenly across the corpus size
classes — deterministic per seed. The selected arenas are recorded in the
results document for reproducibility.
"""

from __future__ import annotations

import random
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .algorithms import KNOWN_ALGORITHMS, find_path
from .mapmodel import MapModel
from .movement import MovementModel
from .pairs import generate_pairs
from .select import walkable_cells

Cell = tuple[int, int]
CONNECTIVITIES: tuple[int, ...] = (4, 8)
# Lazy Theta* is the default comparison entry: it matches full Theta*'s routes
# within ~0.6% cost at 4-10x lower wall time (2026-10-30 decision). Full
# "thetastar" stays available via --algorithms for proof-of-concept figures.
DEFAULT_ENTRIES: tuple[str, ...] = ("astar", "dijkstra", "bfs", "thetastar-lazy", "astar+smoothing")


def _num(value: object) -> float:
    """Narrow a JSON-shaped row value to float (rows are dict[str, object])."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"expected a number in study data, got {value!r}")
    return float(value)


def _opt_num(value: object) -> float | None:
    """Like :func:`_num`, but passes ``None`` through."""
    return None if value is None else _num(value)


def validate_entries(entries: Sequence[str]) -> None:
    """Raise ValueError naming any study entry :func:`find_path` does not accept."""
    unknown = [e for e in entries if e not in KNOWN_ALGORITHMS]
    if unknown:
        raise ValueError(
            f"unknown study entry(ies): {', '.join(unknown)}; use one of {', '.join(KNOWN_ALGORITHMS)}"
        )


def select_arenas(
    corpus: dict[str, dict],
    *,
    areas: Sequence[str] | None = None,
    tags: Sequence[str] | None = None,
    exclude_tags: Sequence[str] | None = None,
    random_n: int | None = None,
    seed: int = 0,
) -> list[str]:
    """Filter the corpus down to the study's arena set (sorted codes).

    ``areas`` restricts to an explicit list; ``tags`` keeps arenas having any of
    the given tags; ``exclude_tags`` drops arenas having any of them. Filters
    combine by intersection. ``random_n`` then draws a stratified sample across
    size classes — an even quota per class, deterministic per seed — from the
    filtered set; when fewer arenas remain than requested, all are kept.
    """
    codes = sorted(corpus)
    if areas:
        unknown = [c for c in areas if c not in corpus]
        if unknown:
            raise ValueError(f"unknown area code(s): {', '.join(sorted(unknown))}")
        wanted = set(areas)
        codes = [c for c in codes if c in wanted]
    if tags:
        tagset = set(tags)
        codes = [c for c in codes if tagset & set(corpus[c].get("tags", []))]
    if exclude_tags:
        exset = set(exclude_tags)
        codes = [c for c in codes if not (exset & set(corpus[c].get("tags", [])))]
    if random_n is not None:
        if random_n < 1:
            raise ValueError(f"random_n must be >= 1, got {random_n}")
        by_size: dict[str, list[str]] = {}
        for c in codes:
            by_size.setdefault(str(corpus[c].get("size", "?")), []).append(c)
        sizes = sorted(by_size)
        rng = random.Random(seed)
        for s in sizes:
            rng.shuffle(by_size[s])
        base, extra = divmod(random_n, len(sizes)) if sizes else (0, 0)
        picked: list[str] = []
        for i, s in enumerate(sizes):
            quota = base + (1 if i < extra else 0)
            picked.extend(by_size[s][: min(quota, len(by_size[s]))])
        codes = sorted(picked)
    return codes


@dataclass(frozen=True)
class TrialResult:
    """Outcome of one trial of one study cell (entry x connectivity)."""

    success: bool
    path_cost: float
    nodes: int
    wall: float
    path: list[Cell] | None
    error: str | None


def _run_entry(
    m: MapModel,
    start: Cell,
    goal: Cell,
    entry: str,
    conn: int,
    heuristic_name: str,
    inflation: float,
) -> TrialResult:
    """One trial of one study cell (entry x connectivity)."""
    mv = MovementModel(connectivity=conn, heuristic_name=heuristic_name, inflation=inflation)
    r = find_path(m, start, goal, algorithm=entry, movement=mv)
    if not r.success:
        return TrialResult(False, 0.0, r.nodes_expanded, r.wall_time_s, None, r.error)
    return TrialResult(True, r.path_cost, r.nodes_expanded, r.wall_time_s, r.path, None)


@dataclass
class StudyResult:
    """A finished study; ``to_dict`` renders the JSON results document."""

    config: dict[str, object]
    arenas: list[dict[str, object]]
    rows: list[dict[str, object]]
    summary_entries: list[dict[str, object]]
    pair_status: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        return {
            "format": "gridpath.study",
            "version": 1,
            "config": self.config,
            "arenas": self.arenas,
            "results": self.rows,
            "summary": {"entries": self.summary_entries, "pair_status": self.pair_status},
        }


def run_study(
    maps_dir: Path,
    corpus: dict[str, dict],
    *,
    config: dict[str, object],
    arena_codes: Sequence[str],
    entries: Sequence[str],
    per_bucket: int,
    trials: int,
    seed: int,
    heuristic_name: str = "auto",
    inflation: float = 1.0,
    save_paths: bool = True,
    progress: Callable[[str], None] | None = None,
) -> StudyResult:
    """Run the full study and return its results (see :class:`StudyResult`).

    ``config`` is embedded verbatim in the document (scope flags, seed, ...).
    Arena order follows ``arena_codes``; within an arena, pairs follow the
    seeded generator. Raises ValueError on a missing map file; arenas without
    usable walkable cells are skipped with a progress note.
    """
    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}")
    validate_entries(entries)

    arena_docs: list[dict[str, object]] = []
    rows: list[dict[str, object]] = []
    pair_status = {"ok": 0, "mixed": 0, "no_path": 0}

    def note(msg: str) -> None:
        if progress is not None:
            progress(msg)

    for code in arena_codes:
        info = corpus[code]
        map_path = maps_dir / code / "map.json"
        if not map_path.is_file():
            raise ValueError(f"missing {map_path}; run bg2maps extract-all first")
        m = MapModel.from_json(map_path)
        cells = walkable_cells(m)
        try:
            pairs = generate_pairs(cells, float(info["diameter"]), n_per_bucket=per_bucket, seed=seed)
        except ValueError as exc:
            note(f"{code}: skipped ({exc})")
            continue

        arena_docs.append(
            {
                "code": code,
                "name": info.get("name"),
                "size": info.get("size"),
                "tags": list(info.get("tags", [])),
                "diameter": float(info["diameter"]),
                "grid": [m.width, m.height],
                "pairs": len(pairs),
            }
        )

        t0 = time.perf_counter()
        for pi, pair in enumerate(pairs):
            found_at: dict[int, bool] = {}
            for entry_name in entries:
                for conn in CONNECTIVITIES:
                    walls: list[float] = []
                    nodes: list[float] = []
                    last: TrialResult | None = None
                    for _t in range(trials):
                        res = _run_entry(
                            m, pair.start, pair.end, entry_name, conn, heuristic_name, inflation
                        )
                        last = res
                        walls.append(res.wall)
                        nodes.append(float(res.nodes))
                    assert last is not None  # trials >= 1, so the loop always ran
                    row: dict[str, object] = {
                        "area": code,
                        "pair": pi,
                        "start": list(pair.start),
                        "goal": list(pair.end),
                        "bucket": pair.bucket,
                        "distance": pair.distance,
                        "entry": entry_name,
                        "connectivity": conn,
                        "success": last.success,
                        "trials": trials,
                        "nodes_expanded_mean": round(statistics.fmean(nodes), 1),
                        "wall_time_s_mean": round(statistics.fmean(walls), 6),
                    }
                    if trials > 1:
                        row["nodes_expanded_stddev"] = round(statistics.stdev(nodes), 1)
                        row["wall_time_s_stddev"] = round(statistics.stdev(walls), 6)
                    if last.success:
                        row["path_cost"] = round(last.path_cost, 3)
                        found_at[conn] = True
                        if save_paths and last.path is not None:
                            row["path"] = [list(c) for c in last.path]
                    else:
                        row["error"] = str(last.error)
                        found_at.setdefault(conn, False)
                    rows.append(row)
            if not any(found_at.values()):
                pair_status["no_path"] += 1
            elif all(found_at.values()):
                pair_status["ok"] += 1
            else:
                pair_status["mixed"] += 1
        elapsed = time.perf_counter() - t0
        note(f"{code}: {len(pairs)} pairs x {len(entries)} entries x {trials} trial(s) — {elapsed:.1f}s")

    summary: list[dict[str, object]] = []
    for entry_name in entries:
        for conn in CONNECTIVITIES:
            sub = [r for r in rows if r["entry"] == entry_name and r["connectivity"] == conn]
            if not sub:
                continue
            ok = [r for r in sub if r["success"]]
            wall_mean = statistics.fmean(_num(r["wall_time_s_mean"]) for r in ok) if ok else None
            nodes_mean = statistics.fmean(_num(r["nodes_expanded_mean"]) for r in ok) if ok else None
            cost_mean = statistics.fmean(_num(r["path_cost"]) for r in ok) if ok else None
            summary.append(
                {
                    "entry": entry_name,
                    "connectivity": conn,
                    "pairs": len(sub),
                    "success_rate": round(len(ok) / len(sub), 3),
                    "wall_time_s_mean": round(wall_mean, 6) if wall_mean is not None else None,
                    "nodes_expanded_mean": round(nodes_mean, 1) if nodes_mean is not None else None,
                    "path_cost_mean": round(cost_mean, 3) if cost_mean is not None else None,
                }
            )

    return StudyResult(
        config=config,
        arenas=arena_docs,
        rows=rows,
        summary_entries=summary,
        pair_status=pair_status,
    )


def format_summary_table(summary: list[dict[str, object]]) -> str:
    """Render the per-entry summary as an aligned plain-text table."""

    def fmt(value: float | None, spec: str) -> str:
        return format(value, spec) if value is not None else "-"

    header = (
        f"{'entry':<18} {'conn':>4} {'pairs':>6} {'ok%':>6} "
        f"{'cost_mean':>10} {'nodes_mean':>10} {'time_ms_mean':>12}"
    )
    lines = [header, "-" * len(header)]
    for s in summary:
        wall_s = _opt_num(s["wall_time_s_mean"])
        wall_ms = wall_s * 1000.0 if wall_s is not None else None
        lines.append(
            f"{s['entry']!s:<18} {int(_num(s['connectivity'])):>4} {int(_num(s['pairs'])):>6} "
            f"{_num(s['success_rate']) * 100:>5.1f}% {fmt(_opt_num(s['path_cost_mean']), '>10.2f')} "
            f"{fmt(_opt_num(s['nodes_expanded_mean']), '>10.1f')} {fmt(wall_ms, '>12.3f')}"
        )
    return "\n".join(lines)
