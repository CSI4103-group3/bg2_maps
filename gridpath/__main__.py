"""CLI for pathfinding simulations on gridpath.map files.

Examples:
  python -m gridpath pathfind --map maps/AR0022/map.json --start 5,5 --goal 40,40
  python -m gridpath pathfind --map maps/AR0022/map.json --out run1   # auto start/goal
  python -m gridpath walkable --map maps/AR0022/map.json              # list walkable cells
  python -m gridpath pairs --area AR0022,OH6000 --per-bucket 5 --seed 1
  python -m gridpath benchmark --map map.json --pairs pairs.json
  python -m gridpath simulate --map maps/AR0022/map.json --blocker 24,40 \
      --out sim1   # walk around stationary blockers, one frame per tick
  python -m gridpath study --areas AR0022,OH6000 --per-bucket 3 --trials 1 --out smoke1
  python -m gridpath serve   # interactive HTML map viewer at http://127.0.0.1:8321/
"""

import argparse
import json
import sys
from pathlib import Path

from .algorithms import KNOWN_ALGORITHMS, find_path
from .config import configured_path
from .heuristics import HEURISTICS
from .mapmodel import MapModel
from .movement import MovementModel
from .obstacles import Blocker, ObstacleWorld, SimConfig, simulate
from .pairs import generate_pairs
from .select import farthest_pair, farthest_point, nearest_walkable, walkable_cells
from .smoothing import waypoint_cost
from .study import DEFAULT_ENTRIES, format_summary_table, run_study, select_arenas
from .viewer import serve_viewer
from .visualize import (
    ROUTE_COLORS,
    ROUTE_LINESTYLES,
    annotate_multi_search,
    annotate_search,
    annotate_simulation,
    display_name,
    display_ties,
    render_map,
    route_label,
)

RUNS_DIR = configured_path("paths", "runs_dir", "runs")
MAPS_DIR = configured_path("paths", "maps_dir", "maps")

#: Default algorithm list for `multipath` (lazy-first; full Theta* and
#: astar+smoothing stay opt-in via --algorithms).
DEFAULT_MULTI_ALGORITHMS = "thetastar-lazy,astar,dijkstra,bfs"


def _parse_cell(text: str) -> tuple[int, int]:
    try:
        x, y = text.split(",")
        return int(x), int(y)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected X,Y, got {text!r}") from exc


def _guard_out(path: Path, force: bool) -> None:
    """Refuse to clobber an existing run title or output file without --force."""
    if path.exists() and not force:
        raise ValueError(f"{path} already exists; pass --force to overwrite it")


def _snap_cell(m: MapModel, label: str, cell: tuple[int, int], notes: list[str]) -> tuple[int, int]:
    """Return a usable cell: ``cell`` itself, or the nearest walkable one."""
    snapped = nearest_walkable(m, cell[0], cell[1])
    if snapped is None:
        raise ValueError(f"map {m.name!r} has no walkable cells")
    if snapped != cell:
        reason = "out of bounds" if not m.in_bounds(cell[0], cell[1]) else "not walkable"
        notes.append(
            f"{label} ({cell[0]}, {cell[1]}) is {reason}; using nearest walkable cell "
            f"({snapped[0]}, {snapped[1]})"
        )
    return snapped


def _resolve_endpoints(
    m: MapModel,
    start: tuple[int, int] | None,
    goal: tuple[int, int] | None,
    connectivity: int = 4,
) -> tuple[tuple[int, int], tuple[int, int], list[str]]:
    """Fill in missing endpoints from the furthest connected walkable points, then snap."""
    notes: list[str] = []
    if start is None and goal is None:
        pair = farthest_pair(m, connectivity)
        if pair is None:
            raise ValueError(f"map {m.name!r} has no walkable cells")
        start, goal = pair
        notes.append(f"no start/goal given; using approximate furthest connected pair {start} -> {goal}")
    elif start is None and goal is not None:
        picked = farthest_point(m, goal, connectivity)
        if picked is None:
            raise ValueError(f"map {m.name!r} has no walkable cells")
        start = picked
        notes.append(f"no start given; using walkable cell furthest from goal {goal} (same component)")
    elif goal is None and start is not None:
        picked = farthest_point(m, start, connectivity)
        if picked is None:
            raise ValueError(f"map {m.name!r} has no walkable cells")
        goal = picked
        notes.append(f"no goal given; using walkable cell furthest from start {start} (same component)")
    if start is None or goal is None:
        # unreachable (every combination is handled above); keeps the type checker honest
        raise ValueError("unreachable: an endpoint was not resolved")
    start = _snap_cell(m, "start", start, notes)
    goal = _snap_cell(m, "goal", goal, notes)
    return start, goal, notes


def cmd_pathfind(args: argparse.Namespace) -> int:
    run_dir = RUNS_DIR / args.out if args.out else None
    if run_dir is not None:
        _guard_out(run_dir, args.force)
    m = MapModel.from_json(args.map)
    mv = MovementModel(
        connectivity=args.connectivity, heuristic_name=args.heuristic, inflation=args.inflation
    )
    start, goal, notes = _resolve_endpoints(m, args.start, args.goal, args.connectivity)
    result = find_path(m, start, goal, algorithm=args.algorithm, movement=mv)
    doc: dict[str, object] = result.to_dict()
    doc["start"] = list(start)
    doc["goal"] = list(goal)
    if notes:
        doc["notes"] = notes
    if run_dir is not None and result.success:
        run_dir.mkdir(parents=True, exist_ok=True)
        background = args.background
        if background is None:
            sibling = args.map.parent / "background.png"
            if sibling.is_file():
                background = sibling
        base = render_map(m, background=background)
        annotate_search(m, base, result.path, result.explored, start, goal, run_dir / "annotated.png")
        route: dict[str, object] = {"map": str(args.map), **doc}
        _ = (run_dir / "route.json").write_text(json.dumps(route, indent=1), encoding="utf-8")
    print(json.dumps(doc, indent=1))
    return 0 if result.success else 2


def cmd_multipath(args: argparse.Namespace) -> int:
    """Run every (algorithm, goal) combination and draw all routes on one image."""
    run_dir = RUNS_DIR / args.out if args.out else None
    if run_dir is not None:
        _guard_out(run_dir, args.force)
    m = MapModel.from_json(args.map)
    blockers = [Blocker(id=f"b{i + 1}", cells=(c,)) for i, c in enumerate(args.blocker or [])]
    plan_map = ObstacleWorld(m, blockers).effective_map() if blockers else m
    mv = MovementModel(
        connectivity=args.connectivity, heuristic_name=args.heuristic, inflation=args.inflation
    )
    goals = list(args.goal) if args.goal else []
    notes: list[str] = []
    if args.start is None and not goals:
        pair = farthest_pair(m, args.connectivity)
        if pair is None:
            raise ValueError(f"map {m.name!r} has no walkable cells")
        start, only_goal = pair
        goals = [only_goal]
        notes.append(
            f"no start/goal given; using approximate furthest connected pair {start} -> {only_goal}"
        )
    elif args.start is None and len(goals) == 1:
        picked = farthest_point(m, goals[0], args.connectivity)
        if picked is None:
            raise ValueError(f"map {m.name!r} has no walkable cells")
        start = picked
        notes.append(
            f"no start given; using walkable cell furthest from goal {goals[0]} (same component)"
        )
    elif args.start is None:
        raise ValueError("multiple --goal values require an explicit --start")
    else:
        start = args.start
    start = _snap_cell(m, "start", start, notes)
    goals = [_snap_cell(m, f"goal {i + 1}", g, notes) for i, g in enumerate(goals)]

    algorithms = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    unknown = [a for a in algorithms if a not in KNOWN_ALGORITHMS]
    if unknown:
        raise ValueError(
            f"unknown algorithm(s): {', '.join(unknown)}; use one of {', '.join(KNOWN_ALGORITHMS)}"
        )

    routes_doc: list[dict[str, object]] = []
    specs: list[tuple[list[tuple[int, int]], str, str, str]] = []
    measured: list[tuple[int, str, float, float]] = []  # (spec index, name part, length, time_ms)
    header = f"{'algorithm':<16} {'goal':<12} {'ok':<5} {'length':>8} {'nodes':>7} {'time_ms':>9}"
    print(header)
    print("-" * len(header))
    for ai, algo in enumerate(algorithms):
        color = ROUTE_COLORS[ai % len(ROUTE_COLORS)]
        for gi, goal in enumerate(goals):
            r = find_path(plan_map, start, goal, algorithm=algo, movement=mv)
            row: dict[str, object] = {"goal": list(goal), **r.to_dict()}
            # Geometric length of the returned path — one measure for every
            # entry (BFS optimises step count, so its search cost is not
            # comparable at conn 8; that one stays in path_cost).
            length = waypoint_cost(r.path) if r.success else 0.0
            if r.success:
                row["path_length"] = length
            routes_doc.append(row)
            length_s = f"{length:.2f}" if r.success else "-"
            print(
                (  # noqa: UP034 - parens keep implicit concatenation explicit for the type checker
                    f"{algo:<16} ({goal[0]},{goal[1]}) {r.success!s:<5} {length_s:>8} "
                    f"{r.nodes_expanded:>7} {r.wall_time_s * 1000.0:>9.3f}"
                )
            )
            if r.success:
                suffix = f" -> ({goal[0]},{goal[1]})" if len(goals) > 1 else ""
                name_part = f"{display_name(algo)}{suffix}"
                time_ms = r.wall_time_s * 1000.0
                label = route_label(name_part, "", length, time_ms)
                specs.append((r.path, color, ROUTE_LINESTYLES[gi % len(ROUTE_LINESTYLES)], label))
                measured.append((len(specs) - 1, name_part, length, time_ms))

    doc: dict[str, object] = {
        "map": str(args.map),
        "start": list(start),
        "connectivity": args.connectivity,
        "heuristic": args.heuristic,
        "inflation": args.inflation,
        "algorithms": algorithms,
        "blockers": [b.to_dict() for b in blockers],
        "routes": routes_doc,
    }
    if notes:
        doc["notes"] = notes
    if measured:
        # Bold every entry whose DISPLAYED value ties for best — the legend
        # rounds to one decimal / whole ms, so sub-display differences are
        # invisible and a lone bold among equal-looking numbers misleads.
        bold_cost = display_ties([t[2] for t in measured], ".1f")
        bold_time = display_ties([t[3] for t in measured], ".0f")
        for i, (idx, name_part, length, time_ms) in enumerate(measured):
            path, color, style, _ = specs[idx]
            label = route_label(
                name_part,
                "",
                length,
                time_ms,
                bold_cost=bold_cost[i],
                bold_time=bold_time[i],
            )
            specs[idx] = (path, color, style, label)
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        _ = (run_dir / "routes.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
        if specs:
            background = args.background
            if background is None:
                sibling = args.map.parent / "background.png"
                if sibling.is_file():
                    background = sibling
            base = render_map(m, background=background)
            annotate_multi_search(
                m,
                base,
                start,
                specs,
                run_dir / "annotated.png",
                title=f"{m.name} (conn {args.connectivity})",
                static_cells=tuple(c for b in blockers for c in b.cells),
            )
        else:
            print(
                "no algorithm found a path; skipping annotated.png",
                file=sys.stderr,
            )
    print(json.dumps(doc, indent=1))
    return 0 if specs else 2


def cmd_simulate(args: argparse.Namespace) -> int:
    """Walk start->goal around stationary blockers; log one frame per tick."""
    run_dir = RUNS_DIR / args.out if args.out else None
    if run_dir is not None:
        _guard_out(run_dir, args.force)
    m = MapModel.from_json(args.map)
    mv = MovementModel(
        connectivity=args.connectivity, heuristic_name=args.heuristic, inflation=args.inflation
    )
    start, goal, notes = _resolve_endpoints(m, args.start, args.goal, args.connectivity)

    blockers = [Blocker(id=f"b{i + 1}", cells=(c,)) for i, c in enumerate(args.blocker or [])]

    config = SimConfig(algorithm=args.algorithm, movement=mv)
    result = simulate(m, start, goal, blockers, config)
    print(
        f"success: {result.success}  steps: {result.steps_moved}  distance: {result.distance:.1f}"
    )
    if result.error:
        print(f"error: {result.error}", file=sys.stderr)

    doc: dict[str, object] = {
        "map": str(args.map),
        "start": list(start),
        "goal": list(goal),
        "connectivity": args.connectivity,
        "algorithm": args.algorithm,
        "blockers": [b.to_dict() for b in blockers],
        **result.to_dict(),
    }
    if notes:
        doc["notes"] = notes
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        _ = (run_dir / "sim.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
        if result.success:
            background = args.background
            if background is None:
                sibling = args.map.parent / "background.png"
                if sibling.is_file():
                    background = sibling
            base = render_map(m, background=background)
            annotate_simulation(
                m,
                base,
                [f.agent for f in result.frames],
                start,
                goal,
                run_dir / "annotated.png",
                static_cells=tuple(c for b in blockers for c in b.cells),
                title=f"{m.name} (conn {args.connectivity})",
            )
        else:
            print("simulation failed; skipping annotated.png", file=sys.stderr)
    print(json.dumps(doc, indent=1))
    return 0 if result.success else 2


def _pair_cell(value: object) -> tuple[int, int]:
    """Parse a [x, y] cell from user-supplied pairs JSON."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"expected a [x, y] cell, got {value!r}")
    x, y = value
    return int(x), int(y)


def _num(value: object) -> float:
    """Convert a JSON number (from user-supplied data) to float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"expected a number, got {value!r}")
    return float(value)


def cmd_benchmark(args: argparse.Namespace) -> int:
    if args.out:
        _guard_out(RUNS_DIR / args.out, args.force)
    m = MapModel.from_json(args.map)
    raw = json.loads(Path(args.pairs).read_text(encoding="utf-8"))
    pairs_raw = raw["pairs"] if isinstance(raw, dict) else raw
    if not isinstance(pairs_raw, list):
        raise ValueError("pairs file must contain a 'pairs' list (or be a list itself)")
    pairs: list[dict[str, object]] = [p for p in pairs_raw if isinstance(p, dict)]
    algorithms = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    results: list[dict[str, object]] = []
    mv = MovementModel(
        connectivity=args.connectivity, heuristic_name=args.heuristic, inflation=args.inflation
    )
    for pair in pairs:
        start = _pair_cell(pair["start"])
        goal = _pair_cell(pair["goal"])
        for algo in algorithms:
            r = find_path(m, start, goal, algorithm=algo, movement=mv)
            row: dict[str, object] = {
                "id": str(pair.get("id", f"{start[0]},{start[1]}->{goal[0]},{goal[1]}")),
                "algorithm": algo,
            }
            row.update(r.to_dict())
            results.append(row)

    header = f"{'pair':<24} {'algorithm':<10} {'ok':<5} {'cost':>8} {'nodes':>7} {'time_ms':>9}"
    print(header)
    print("-" * len(header))
    for row in results:
        wall_ms = _num(row["wall_time_s"]) * 1000.0
        print(
            (  # noqa: UP034 - parens keep implicit concatenation explicit for the type checker
                f"{row['id']:<24} {row['algorithm']:<10} {row['success']!s:<5} "
                f"{_num(row['path_cost']):>8.2f} {int(_num(row['nodes_expanded'])):>7} {wall_ms:>9.3f}"
            )
        )
    if args.out:
        run_dir = RUNS_DIR / args.out
        run_dir.mkdir(parents=True, exist_ok=True)
        _ = (run_dir / "results.json").write_text(
            json.dumps({"map": str(args.map), "results": results}, indent=1), encoding="utf-8"
        )
    return 0


def cmd_walkable(args: argparse.Namespace) -> int:
    if args.out is not None:
        _guard_out(Path(args.out), args.force)
    m = MapModel.from_json(args.map)
    cells = walkable_cells(m)
    if cells:
        xs = [c[0] for c in cells]
        ys = [c[1] for c in cells]
        summary = f"{m.name}: {len(cells)} walkable cells (x {min(xs)}-{max(xs)}, y {min(ys)}-{max(ys)})"
    else:
        summary = f"{m.name}: no walkable cells"
    doc: dict[str, object] = {"map": str(args.map), "total": len(cells), "cells": [list(c) for c in cells]}
    if args.out is not None:
        out = Path(args.out)
        _ = out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        print(f"{summary}; wrote {out}", file=sys.stderr)
    else:
        print(summary, file=sys.stderr)
        print(json.dumps(doc, indent=1))
    return 0


def cmd_pairs(args: argparse.Namespace) -> int:
    if args.out is not None:
        _guard_out(Path(args.out), args.force)
    codes = [c.strip().upper() for c in args.area.split(",") if c.strip()]
    corpus_path = MAPS_DIR / "corpus.json"
    if not corpus_path.is_file():
        raise ValueError(f"missing {corpus_path}; run scripts/make_corpus.py first")
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))["areas"]

    docs: list[dict[str, object]] = []
    total = 0
    for code in codes:
        wpath = MAPS_DIR / code / "walkable.json"
        cells_raw = json.loads(wpath.read_text(encoding="utf-8"))["cells"]
        cells = [tuple(c) for c in cells_raw]
        diameter = float(corpus[code]["diameter"])
        pairs = generate_pairs(cells, diameter, n_per_bucket=args.per_bucket, seed=args.seed)
        total += len(pairs)
        docs.append(
            {
                "area": code,
                "diameter": diameter,
                "seed": args.seed,
                "per_bucket": args.per_bucket,
                "pairs": [
                    {"start": list(p.start), "end": list(p.end), "bucket": p.bucket, "distance": p.distance}
                    for p in pairs
                ],
            }
        )

    payload: object = docs[0] if len(docs) == 1 else docs
    text = json.dumps(payload, indent=1)
    if args.out is not None:
        out = Path(args.out)
        _ = out.write_text(text + "\n", encoding="utf-8")
        print(f"{len(docs)} area(s), {total} pairs; wrote {out}", file=sys.stderr)
    else:
        print(text)
    return 0


def cmd_study(args: argparse.Namespace) -> int:
    corpus_path = MAPS_DIR / "corpus.json"
    if not corpus_path.is_file():
        raise ValueError(f"missing {corpus_path}; run scripts/make_corpus.py first")
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))["areas"]

    other_scopes = bool(args.areas or args.tags or args.exclude_tags or args.random is not None)
    if args.all and other_scopes:
        raise ValueError("--all cannot be combined with --areas/--tags/--exclude-tags/--random")
    if not args.all and not other_scopes:
        raise ValueError("choose a scope: --areas, --tags, --random N, or --all")

    def split_csv(value: str | None) -> list[str] | None:
        items = [x.strip() for x in (value.split(",") if value else []) if x.strip()]
        return items or None

    areas = split_csv(args.areas)
    tags = split_csv(args.tags)
    exclude_tags = split_csv(args.exclude_tags)
    codes = (
        sorted(corpus)
        if args.all
        else select_arenas(
            corpus,
            areas=areas,
            tags=tags,
            exclude_tags=exclude_tags,
            random_n=args.random,
            seed=args.seed,
        )
    )
    if not codes:
        raise ValueError("scope matched no arenas; check the tags/codes against maps/corpus.json")

    entries = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    run_dir = RUNS_DIR / args.out
    _guard_out(run_dir, args.force)

    config: dict[str, object] = {
        "scope": {
            "areas": areas,
            "tags": tags,
            "exclude_tags": exclude_tags,
            "random_n": args.random,
            "all": args.all,
        },
        "seed": args.seed,
        "per_bucket": args.per_bucket,
        "trials": args.trials,
        "entries": entries,
        "connectivities": [4, 8],
        "heuristic": args.heuristic,
        "inflation": args.inflation,
        "save_paths": not args.no_paths,
    }
    print(f"study: {len(codes)} arena(s): {', '.join(codes)}", file=sys.stderr)
    result = run_study(
        MAPS_DIR,
        corpus,
        config=config,
        arena_codes=codes,
        entries=entries,
        per_bucket=args.per_bucket,
        trials=args.trials,
        seed=args.seed,
        heuristic_name=args.heuristic,
        inflation=args.inflation,
        save_paths=not args.no_paths,
        progress=lambda msg: print(msg, file=sys.stderr, flush=True),
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    _ = (run_dir / "results.json").write_text(json.dumps(result.to_dict(), indent=1), encoding="utf-8")
    status = result.pair_status
    print(
        f"pairs: {status['ok']} ok, {status['mixed']} mixed, {status['no_path']} no-path; "
        f"wrote {run_dir / 'results.json'}",
        file=sys.stderr,
    )
    print(format_summary_table(result.summary_entries))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Start the interactive HTML map viewer (local web server)."""
    try:
        return serve_viewer(
            host=args.host,
            port=args.port,
            maps_dir=args.maps_dir or MAPS_DIR,
            runs_dir=args.runs_dir or RUNS_DIR,
            open_browser=not args.no_browser,
        )
    except KeyboardInterrupt:
        print("viewer stopped")
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gridpath", description="Grid pathfinding simulations")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_heuristic_flags(p: argparse.ArgumentParser) -> None:
        _ = p.add_argument(
            "--heuristic",
            default="auto",
            choices=["auto", *HEURISTICS],
            help="A* heuristic (default auto: manhattan at conn 4, octile at conn 8)",
        )
        _ = p.add_argument(
            "--inflation",
            type=float,
            default=1.0,
            help="heuristic inflation w for weighted A* (>1 faster but suboptimal; default 1.0)",
        )

    p_pf = sub.add_parser("pathfind", help="run one search and print metrics")
    add_heuristic_flags(p_pf)
    _ = p_pf.add_argument("--map", required=True, type=Path)
    _ = p_pf.add_argument(
        "--start", type=_parse_cell, default=None, help="X,Y start cell (default: pick automatically)"
    )
    _ = p_pf.add_argument(
        "--goal", type=_parse_cell, default=None, help="X,Y goal cell (default: pick automatically)"
    )
    _ = p_pf.add_argument("--algorithm", default="astar", choices=KNOWN_ALGORITHMS)
    _ = p_pf.add_argument("--connectivity", type=int, default=4, choices=[4, 8])
    _ = p_pf.add_argument(
        "--background",
        type=Path,
        default=None,
        help="background PNG to composite (default: background.png next to the map file)",
    )
    _ = p_pf.add_argument(
        "--out", type=str, default=None,
        help="run title; annotated.png + route.json are written to runs/<title>/",
    )
    _ = p_pf.add_argument("--force", action="store_true", help="overwrite an existing run title")
    p_pf.set_defaults(func=cmd_pathfind)

    p_mp = sub.add_parser(
        "multipath",
        help="draw several routes on one map: listed algorithms x goals (fan-out via repeated --goal)",
    )
    add_heuristic_flags(p_mp)
    _ = p_mp.add_argument("--map", required=True, type=Path)
    _ = p_mp.add_argument(
        "--start", type=_parse_cell, default=None, help="X,Y start cell (default: pick automatically)"
    )
    _ = p_mp.add_argument(
        "--goal",
        type=_parse_cell,
        action="append",
        default=None,
        metavar="X,Y",
        help=(
            "goal cell; repeat for a fan-out from one start "
            "(default: furthest connected point, same component)"
        ),
    )
    _ = p_mp.add_argument(
        "--algorithms",
        default=DEFAULT_MULTI_ALGORITHMS,
        help=(
            "comma-separated algorithms to draw; any of "
            + ", ".join(KNOWN_ALGORITHMS)
            + f" (default: {DEFAULT_MULTI_ALGORITHMS})"
        ),
    )
    _ = p_mp.add_argument("--connectivity", type=int, default=4, choices=[4, 8])
    _ = p_mp.add_argument(
        "--blocker",
        type=_parse_cell,
        action="append",
        default=None,
        metavar="X,Y",
        help="static blocker cell; repeat for several (routes plan around it)",
    )
    _ = p_mp.add_argument(
        "--background",
        type=Path,
        default=None,
        help="background PNG to composite (default: background.png next to the map file)",
    )
    _ = p_mp.add_argument(
        "--out", type=str, default=None,
        help="run title; annotated.png + routes.json are written to runs/<title>/",
    )
    _ = p_mp.add_argument("--force", action="store_true", help="overwrite an existing run title")
    p_mp.set_defaults(func=cmd_multipath)

    p_sim = sub.add_parser(
        "simulate",
        help="walk start->goal around stationary blockers; per-tick frame log + final-frame render",
    )
    add_heuristic_flags(p_sim)
    _ = p_sim.add_argument("--map", required=True, type=Path)
    _ = p_sim.add_argument(
        "--start", type=_parse_cell, default=None, help="X,Y start cell (default: pick automatically)"
    )
    _ = p_sim.add_argument(
        "--goal", type=_parse_cell, default=None, help="X,Y goal cell (default: pick automatically)"
    )
    _ = p_sim.add_argument("--algorithm", default="astar", choices=KNOWN_ALGORITHMS)
    _ = p_sim.add_argument("--connectivity", type=int, default=4, choices=[4, 8])
    _ = p_sim.add_argument(
        "--blocker",
        type=_parse_cell,
        action="append",
        default=None,
        metavar="X,Y",
        help="static blocker cell; repeat for several",
    )
    _ = p_sim.add_argument(
        "--background",
        type=Path,
        default=None,
        help="background PNG to composite (default: background.png next to the map file)",
    )
    _ = p_sim.add_argument(
        "--out", type=str, default=None,
        help="run title; annotated.png + sim.json are written to runs/<title>/",
    )
    _ = p_sim.add_argument("--force", action="store_true", help="overwrite an existing run title")
    p_sim.set_defaults(func=cmd_simulate)

    p_bm = sub.add_parser("benchmark", help="run several start/goal pairs over several algorithms")
    add_heuristic_flags(p_bm)
    _ = p_bm.add_argument("--map", required=True, type=Path)
    _ = p_bm.add_argument(
        "--pairs", required=True, type=Path, help="JSON file with a 'pairs' list of {id,start,goal}"
    )
    _ = p_bm.add_argument("--algorithms", default="astar,dijkstra,bfs,thetastar")
    _ = p_bm.add_argument("--connectivity", type=int, default=4, choices=[4, 8])
    _ = p_bm.add_argument(
        "--out", type=str, default=None, help="run title; results.json is written to runs/<title>/"
    )
    _ = p_bm.add_argument("--force", action="store_true", help="overwrite an existing run title")
    p_bm.set_defaults(func=cmd_benchmark)

    p_wk = sub.add_parser("walkable", help="list every walkable cell of a map")
    _ = p_wk.add_argument("--map", required=True, type=Path)
    _ = p_wk.add_argument(
        "--out", type=Path, default=None, help="write the cell list JSON to this file instead of stdout"
    )
    _ = p_wk.add_argument("--force", action="store_true", help="overwrite an existing output file")
    p_wk.set_defaults(func=cmd_walkable)

    p_pr = sub.add_parser("pairs", help="generate seeded start/goal pairs in distance buckets")
    _ = p_pr.add_argument(
        "--area",
        required=True,
        help="comma-separated area codes (e.g. AR0022,OH6000); reads maps/<AREA>/walkable.json",
    )
    _ = p_pr.add_argument(
        "--per-bucket", type=int, default=5, help="pairs per distance bucket (default: 5)"
    )
    _ = p_pr.add_argument("--seed", type=int, default=0, help="RNG seed (default: 0)")
    _ = p_pr.add_argument(
        "--out", type=Path, default=None, help="write the pairs JSON to this file instead of stdout"
    )
    _ = p_pr.add_argument("--force", action="store_true", help="overwrite an existing output file")
    p_pr.set_defaults(func=cmd_pairs)

    p_st = sub.add_parser(
        "study", help="run the entry x connectivity study over scoped arenas (needs a scope or --all)"
    )
    add_heuristic_flags(p_st)
    _ = p_st.add_argument("--areas", default=None, help="comma-separated area codes (e.g. AR0022,OH6000)")
    _ = p_st.add_argument(
        "--tags", default=None, help="include arenas having any of these tags (comma-separated)"
    )
    _ = p_st.add_argument(
        "--exclude-tags", default=None, help="exclude arenas having any of these tags (comma-separated)"
    )
    _ = p_st.add_argument(
        "--random",
        type=int,
        default=None,
        metavar="N",
        help="sample N arenas (stratified across size classes) from the filtered set",
    )
    _ = p_st.add_argument("--all", action="store_true", help="use the full corpus (no filtering)")
    _ = p_st.add_argument(
        "--seed", type=int, default=0, help="RNG seed for pair generation and arena sampling (default: 0)"
    )
    _ = p_st.add_argument(
        "--per-bucket", type=int, default=5, help="pairs per distance bucket (default: 5)"
    )
    _ = p_st.add_argument(
        "--trials", type=int, default=3, help="repetitions per study cell for mean/stddev (default: 3)"
    )
    _ = p_st.add_argument(
        "--algorithms",
        default=",".join(DEFAULT_ENTRIES),
        help=(
            "comma-separated study entries; any of "
            + ", ".join(KNOWN_ALGORITHMS)
            + f" (default: {','.join(DEFAULT_ENTRIES)})"
        ),
    )
    _ = p_st.add_argument("--no-paths", action="store_true", help="do not store the paths in results.json")
    _ = p_st.add_argument(
        "--out", required=True, type=str, help="run title; results.json is written to runs/<title>/"
    )
    _ = p_st.add_argument("--force", action="store_true", help="overwrite an existing run title")
    p_st.set_defaults(func=cmd_study)

    p_sv = sub.add_parser(
        "serve", help="run the interactive HTML map viewer (local web server over maps/)"
    )
    _ = p_sv.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1)")
    _ = p_sv.add_argument("--port", type=int, default=8321, help="port (default 8321)")
    _ = p_sv.add_argument(
        "--maps-dir", type=Path, default=None, help=f"maps directory (default: {MAPS_DIR})"
    )
    _ = p_sv.add_argument(
        "--runs-dir", type=Path, default=None, help=f"runs directory (default: {RUNS_DIR})"
    )
    _ = p_sv.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    p_sv.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
