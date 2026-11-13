"""Rendering of maps, walkability overlays and search results (Pillow + matplotlib)."""

import itertools
import math
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.legend import Legend
from PIL import Image

from .mapmodel import MapModel


def render_map(
    m: MapModel,
    background: str | Path | None = None,
    out_path: str | Path | None = None,
    overlay_alpha: float = 0.55,
) -> np.ndarray:
    """Composite the (optional) original background with the walkability overlay.

    Returns an RGB uint8 array and optionally saves it to ``out_path``.
    """
    w_px, h_px = m.map_size_px
    if background is not None:
        img = Image.open(background).convert("RGB")
        if img.size != (w_px, h_px):
            img = img.resize((w_px, h_px), Image.Resampling.NEAREST)
        base = np.asarray(img, dtype=np.float32)
    else:
        base = np.full((h_px, w_px, 3), 48.0, dtype=np.float32)

    walk_img = (
        Image.fromarray((m.walkable * 255).astype(np.uint8)).resize((w_px, h_px), Image.Resampling.NEAREST)
    )
    mask = np.asarray(walk_img, dtype=bool)
    out = base.copy()
    green = np.array([0.0, 200.0, 60.0])
    out[mask] = base[mask] * (1.0 - overlay_alpha) + green * overlay_alpha
    out = np.clip(out, 0, 255).astype(np.uint8)
    if out_path is not None:
        Image.fromarray(out).save(out_path)
    return out


def annotate_search(
    m: MapModel,
    base_rgb: np.ndarray,
    path: list[tuple[int, int]],
    explored: list[tuple[int, int]],
    start: tuple[int, int],
    goal: tuple[int, int],
    out_path: str | Path,
) -> None:
    """Save an annotated image: base map + explored nodes + route + endpoints."""
    w_px, h_px = m.map_size_px

    def center(cell: tuple[int, int]) -> tuple[float, float]:
        x, y = cell
        return x * m.cell_size_x + m.cell_size_x / 2.0, y * m.cell_size_y + m.cell_size_y / 2.0

    fig, ax = plt.subplots(figsize=(max(4.0, w_px / 96.0), max(3.0, h_px / 96.0)), dpi=100)
    _ = ax.imshow(base_rgb)
    if explored:
        pts = np.array([center(c) for c in explored], dtype=float)
        _ = ax.scatter(pts[:, 0], pts[:, 1], s=4, c="cyan", alpha=0.30, linewidths=0)
    if path:
        pts = np.array([center(c) for c in path], dtype=float)
        _ = ax.plot(pts[:, 0], pts[:, 1], color="red", linewidth=2.5, solid_capstyle="round")
    sx, sy = center(start)
    gx, gy = center(goal)
    _ = ax.plot(sx, sy, marker="o", markersize=12, mfc="lime", mec="black")
    _ = ax.plot(gx, gy, marker="X", markersize=14, mfc="red", mec="black")
    _ = ax.set_xticks([])
    _ = ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


#: Distinct route colors for multi-path renders (assigned per algorithm).
#: Kept clear of the green walkable tint so every route stays readable.
ROUTE_COLORS: tuple[str, ...] = ("#d62728", "#1f77b4", "#17becf", "#9467bd", "#ff7f0e", "#8c564b")
#: Line styles cycled across goals when one start fans out to several.
ROUTE_LINESTYLES: tuple[str, ...] = ("-", "--", "-.", ":")

#: Lateral spacing (px) between routes' lanes in multi-path renders.
_LANE_GAP_PX = 4.0

#: Prettified algorithm names for legend display (raw names stay in JSON/tables).
ALGORITHM_DISPLAY_NAMES: dict[str, str] = {
    "astar": "A*",
    "dijkstra": "Dijkstra",
    "bfs": "BFS",
    "thetastar": "Theta*",
    "thetastar-lazy": "Theta* (lazy)",
    "astar+smoothing": "A* + smoothing",
}


def display_name(algorithm: str) -> str:
    """Human-friendly algorithm name for legends (unknown names pass through)."""
    return ALGORITHM_DISPLAY_NAMES.get(algorithm, algorithm)


def _bold(value: str) -> str:
    """Wrap a legend number in mathtext so it renders bold."""
    return "$" + "\\mathbf{" + value + "}$"


def route_label(
    name: str,
    suffix: str,
    length: float,
    time_ms: float,
    *,
    bold_cost: bool = False,
    bold_time: bool = False,
) -> str:
    """Legend label ``<name><suffix>  <length>  <time> ms``.

    Entries tied for best cost/time get their number rendered bold via
    mathtext — only the winning numbers, the rest of the row stays regular.
    """
    cost = _bold(f"{length:.1f}") if bold_cost else f"{length:.1f}"
    time = _bold(f"{time_ms:.0f}") if bold_time else f"{time_ms:.0f}"
    return f"{name}{suffix}  {cost}  {time} ms"


def display_ties(values: list[float], fmt: str) -> list[bool]:
    """Flags marking the entries whose displayed value ties for the minimum.

    The legend rounds (``fmt``, e.g. ``".1f"`` / ``".0f"``), so values that
    only differ below display precision count as ties — bolding a single
    entry among equal-looking numbers would be misleading.
    """
    best = f"{min(values):{fmt}}"
    return [f"{v:{fmt}}" == best for v in values]


LegendLoc = Literal["upper left", "upper right", "lower left", "lower right"]


def _best_legend_corner(m: MapModel, route_occ: np.ndarray) -> LegendLoc:
    """Pick the least busy corner for the legend.

    Corners a drawn route passes through (within one cell of margin) lose;
    among the rest, prefer less route coverage, then more unwalkable ground
    (better contrast for the white box).
    """
    h, w = m.walkable.shape
    bw = max(1, int(w * 0.3))
    bh = max(1, int(h * 0.3))
    corners: dict[LegendLoc, tuple[np.ndarray, np.ndarray]] = {
        "upper left": (m.walkable[:bh, :bw], route_occ[:bh, :bw]),
        "upper right": (m.walkable[:bh, w - bw :], route_occ[:bh, w - bw :]),
        "lower left": (m.walkable[h - bh :, :bw], route_occ[h - bh :, :bw]),
        "lower right": (m.walkable[h - bh :, w - bw :], route_occ[h - bh :, w - bw :]),
    }

    def key(name: LegendLoc) -> tuple[bool, float, float]:
        walk_block, route_block = corners[name]
        route_frac = float(route_block.mean())
        # min(): no route coverage first, then less route, then more unwalkable
        return (route_frac > 0.02, route_frac, float(walk_block.mean()))

    return min(corners, key=key)


#: Legend size multipliers: the box starts large and shrinks until it clears
#: the drawn routes. Growth over empty (unwalkable) ground may be generous;
#: covering walkable ground is capped lower so it never dominates the map.
_LEGEND_MAX_SCALE = 3.0
_LEGEND_MAX_SCALE_WALKABLE = 1.5
_LEGEND_MIN_SCALE = 0.8
#: Fraction of the map a legend box may occupy. Kept modest so that on small
#: maps — where an empty corner can be half the image — filling it does not
#: make the legend dominate; on large maps the walkable/pass-2 limits bind
#: first and these caps are rarely reached.
_LEGEND_MAX_WIDTH_FRACTION = 0.25
_LEGEND_MAX_HEIGHT_FRACTION = 0.18


def _route_cells(m: MapModel, paths: list[list[tuple[int, int]]]) -> np.ndarray:
    """Cells covered by any route (segments interpolated), dilated by one cell."""
    occ = np.zeros((m.height, m.width), dtype=bool)
    for path in paths:
        if not path:
            continue
        x0, y0 = path[0]
        occ[y0, x0] = True
        for x1, y1 in path[1:]:
            steps = max(abs(x1 - x0), abs(y1 - y0))
            for i in range(1, steps + 1):
                x = round(x0 + (x1 - x0) * i / steps)
                y = round(y0 + (y1 - y0) * i / steps)
                occ[y, x] = True
            x0, y0 = x1, y1
    dilated = np.zeros_like(occ)
    dilated[1:, :] |= occ[:-1, :]
    dilated[:-1, :] |= occ[1:, :]
    dilated[:, 1:] |= occ[:, :-1]
    dilated[:, :-1] |= occ[:, 1:]
    return occ | dilated


def _legend_cell_range(
    m: MapModel, ax: Axes, legend: Legend
) -> tuple[int, int, int, int] | None:
    """Cell range (cx0, cy0, cx1, cy1) covered by the rendered legend box.

    Includes a 1-cell margin; None when the box lies entirely off-map.
    """
    inv = ax.transData.inverted()
    box = legend.get_window_extent()  # no renderer arg: matplotlib asks the canvas itself
    p0 = inv.transform((box.x0, box.y0))
    p1 = inv.transform((box.x1, box.y1))
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    if x1 < 0 or y1 < 0 or x0 >= m.width * m.cell_size_x or y0 >= m.height * m.cell_size_y:
        return None
    cx0 = max(0, int(x0 // m.cell_size_x) - 1)
    cy0 = max(0, int(y0 // m.cell_size_y) - 1)
    cx1 = min(m.width - 1, int(x1 // m.cell_size_x) + 1)
    cy1 = min(m.height - 1, int(y1 // m.cell_size_y) + 1)
    return cx0, cy0, cx1, cy1


def _legend_fits(
    m: MapModel,
    ax: Axes,
    legend: Legend,
    route_occ: np.ndarray,
    w_px: int,
    h_px: int,
    avoid_walkable: bool,
) -> bool:
    """Whether the rendered legend box may stay at its current size.

    Hard limits: it must not cover a route (1-cell margin included) and must
    not dominate the map (fraction caps). With ``avoid_walkable`` set it must
    additionally stay on unwalkable ground.
    """
    rng = _legend_cell_range(m, ax, legend)
    if rng is None:
        return False
    cx0, cy0, cx1, cy1 = rng
    block = (slice(cy0, cy1 + 1), slice(cx0, cx1 + 1))
    if bool(route_occ[block].any()):
        return False
    box = legend.get_window_extent()
    if box.width > _LEGEND_MAX_WIDTH_FRACTION * w_px:
        return False
    if box.height > _LEGEND_MAX_HEIGHT_FRACTION * h_px:
        return False
    return not (avoid_walkable and bool(m.walkable[block].any()))


def _grow_legend(
    m: MapModel,
    ax: Axes,
    title: str | None,
    loc: LegendLoc,
    route_occ: np.ndarray,
    w_px: int,
    h_px: int,
    avoid_walkable: bool,
) -> None:
    """Create the legend at the largest scale that fits (floor as best effort)."""
    max_scale = _LEGEND_MAX_SCALE if avoid_walkable else _LEGEND_MAX_SCALE_WALKABLE
    scale = max_scale
    while True:
        candidate = ax.legend(
            title=title,
            fontsize=9.0 * scale,
            title_fontsize=12.0 * scale,
            loc=loc,
            framealpha=0.9,
        )
        fits = _legend_fits(m, ax, candidate, route_occ, w_px, h_px, avoid_walkable)
        if fits or scale <= _LEGEND_MIN_SCALE:
            return  # keep the candidate: it fits, or we hit the floor (best effort)
        candidate.remove()
        scale *= 0.8


def annotate_multi_search(
    m: MapModel,
    base_rgb: np.ndarray,
    start: tuple[int, int],
    routes: list[tuple[list[tuple[int, int]], str, str, str]],
    out_path: Path,
    title: str | None = None,
    static_cells: tuple[tuple[int, int], ...] = (),
) -> None:
    """Save a multi-route image: one colored polyline per (algorithm, goal).

    ``routes`` items are ``(path, color, linestyle, legend label)``; empty
    paths (failed searches) are skipped. Routes are drawn longest-first so
    shorter (usually better) routes end up on top at crossings, each with a
    dark halo for contrast against the walkable tint (halos first, then all
    lines, so a route's halo never erases another route). Every route is
    shifted into its own lateral lane (lane index x spacing, perpendicular to
    its start-to-goal direction), so no route can ever hide under another —
    agreeing routes appear as tight parallel lines, diverging ones spread
    apart. The shared start is drawn once and each distinct route endpoint
    gets an X marker. No explored-node scatter — it would blur across routes.

    The legend (optional ``title`` row plus one entry per route) is placed in
    the least busy corner — corners a route passes through lose, then less
    route coverage, then more unwalkable ground — and grown from large until
    it would touch a route or exceed map-proportional size caps. Growth over
    empty (unwalkable) ground may be generous; if no empty corner exists the
    legend is allowed to cover route-free walkable space at a smaller size.
    The view stays pinned to the image, so no white letterboxing appears.
    Labels may embed mathtext; the CLI uses :func:`route_label` to bold only
    the best-cost and best-time numbers.

    Optional ``static_cells`` (blocker footprints the routes plan around) are
    drawn as dark-red cell-sized squares with a legend entry.
    """
    w_px, h_px = m.map_size_px

    def center(cell: tuple[int, int]) -> tuple[float, float]:
        x, y = cell
        return x * m.cell_size_x + m.cell_size_x / 2.0, y * m.cell_size_y + m.cell_size_y / 2.0

    drawn = [r for r in routes if r[0]]

    def pixel_length(path: list[tuple[int, int]]) -> float:
        pts = [center(c) for c in path]
        return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in itertools.pairwise(pts))

    order = sorted(range(len(drawn)), key=lambda i: -pixel_length(drawn[i][0]))

    fig, ax = plt.subplots(figsize=(max(4.0, w_px / 96.0), max(3.0, h_px / 96.0)), dpi=100)
    _ = ax.imshow(base_rgb)
    # Pin the view to the image: lane offsets can push route points a few px
    # past an edge, and any out-of-image point would trigger autoscaling, which
    # letterboxes the map inside white space (tight crop then keeps it).
    ax.autoscale(False)
    endpoints: list[tuple[int, int]] = []
    rendered: list[tuple[list[tuple[float, float]], str, str, str]] = []
    for lane, i in enumerate(order):
        path, color, style, label = drawn[i]
        pts = [center(c) for c in path]
        ox = oy = 0.0
        if lane > 0:
            dx = pts[-1][0] - pts[0][0]
            dy = pts[-1][1] - pts[0][1]
            length = math.hypot(dx, dy)
            if length > 0:
                ox = -dy / length * _LANE_GAP_PX * lane
                oy = dx / length * _LANE_GAP_PX * lane
        rendered.append(([(x + ox, y + oy) for x, y in pts], color, style, label))
        if path[-1] not in endpoints:
            endpoints.append(path[-1])
    # Two passes: all halos first, then all colored lines — so a route's halo
    # never erases another route's line where the two cross.
    for shifted, *_rest in rendered:
        _ = ax.plot(
            [p[0] for p in shifted],
            [p[1] for p in shifted],
            color="black",
            linewidth=4.5,
            solid_capstyle="round",
        )
    for shifted, color, style, label in rendered:
        _ = ax.plot(
            [p[0] for p in shifted],
            [p[1] for p in shifted],
            color=color,
            linewidth=2.5,
            linestyle=style,
            solid_capstyle="round",
            label=label,
        )
    sx, sy = center(start)
    _ = ax.plot(sx, sy, marker="o", markersize=12, mfc="white", mec="black")
    for ex, ey in (center(c) for c in endpoints):
        _ = ax.plot(ex, ey, marker="X", markersize=14, mfc="white", mec="black")
    if static_cells:
        # Blocker footprints: one square per cell, sized to the (smaller) cell edge.
        px_per_cell = min(m.cell_size_x, m.cell_size_y) * 100.0 / 96.0
        square_s = (0.85 * px_per_cell) ** 2 * (72.0 / 100.0) ** 2
        pts = np.array([center(c) for c in static_cells], dtype=float)
        _ = ax.scatter(
            pts[:, 0], pts[:, 1], s=square_s, marker="s", c="#8b0000", edgecolors="black",
            label="static blocker",
        )
    if drawn or static_cells:
        route_occ = _route_cells(m, [r[0] for r in drawn])
        loc = _best_legend_corner(m, route_occ)
        _ = fig.canvas.draw()  # establish transforms so legend extents can be measured
        _grow_legend(m, ax, title, loc, route_occ, w_px, h_px, avoid_walkable=True)
        final = ax.get_legend()
        if final is not None:
            rng = _legend_cell_range(m, ax, final)
            if rng is not None and bool(m.walkable[rng[1] : rng[3] + 1, rng[0] : rng[2] + 1].any()):
                # no empty corner exists: allow a modest legend over route-free walkable space
                _ = final.remove()
                _grow_legend(m, ax, title, loc, route_occ, w_px, h_px, avoid_walkable=False)
    _ = ax.set_xticks([])
    _ = ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def annotate_simulation(
    m: MapModel,
    base_rgb: np.ndarray,
    trajectory: list[tuple[int, int]],
    start: tuple[int, int],
    goal: tuple[int, int],
    out_path: str | Path,
    static_cells: tuple[tuple[int, int], ...] = (),
    title: str | None = None,
) -> None:
    """Save the final frame of a blocker simulation (5d).

    Draws the agent's walked trajectory (halo + line), start/goal markers and
    the blocker footprints as dark-red cell-sized squares. The legend uses the
    same route-aware placement and size caps as :func:`annotate_multi_search`.
    """
    w_px, h_px = m.map_size_px

    def center(cell: tuple[int, int]) -> tuple[float, float]:
        x, y = cell
        return x * m.cell_size_x + m.cell_size_x / 2.0, y * m.cell_size_y + m.cell_size_y / 2.0

    path = list(trajectory)
    fig, ax = plt.subplots(figsize=(max(4.0, w_px / 96.0), max(3.0, h_px / 96.0)), dpi=100)
    _ = ax.imshow(base_rgb)
    ax.autoscale(False)  # keep the view pinned to the image (see annotate_multi_search)
    if len(path) > 1:
        pts = np.array([center(c) for c in path], dtype=float)
        _ = ax.plot(pts[:, 0], pts[:, 1], color="black", linewidth=4.5, solid_capstyle="round")
        _ = ax.plot(
            pts[:, 0],
            pts[:, 1],
            color="#ff7f0e",
            linewidth=2.5,
            solid_capstyle="round",
            label="agent path",
        )
    sx, sy = center(start)
    _ = ax.plot(sx, sy, marker="o", markersize=12, mfc="lime", mec="black")
    gx, gy = center(goal)
    _ = ax.plot(gx, gy, marker="X", markersize=14, mfc="red", mec="black")
    if static_cells:
        # Blocker footprints: one square per cell, sized to the (smaller) cell edge.
        px_per_cell = min(m.cell_size_x, m.cell_size_y) * 100.0 / 96.0
        square_s = (0.85 * px_per_cell) ** 2 * (72.0 / 100.0) ** 2
        pts = np.array([center(c) for c in static_cells], dtype=float)
        _ = ax.scatter(
            pts[:, 0], pts[:, 1], s=square_s, marker="s", c="#8b0000", edgecolors="black",
            label="static blocker",
        )
    if path or static_cells:
        route_occ = _route_cells(m, [path] if len(path) > 1 else [])
        loc = _best_legend_corner(m, route_occ)
        _ = fig.canvas.draw()  # establish transforms so legend extents can be measured
        _grow_legend(m, ax, title, loc, route_occ, w_px, h_px, avoid_walkable=True)
        final = ax.get_legend()
        if final is not None:
            rng = _legend_cell_range(m, ax, final)
            if rng is not None and bool(m.walkable[rng[1] : rng[3] + 1, rng[0] : rng[2] + 1].any()):
                _ = final.remove()
                _grow_legend(m, ax, title, loc, route_occ, w_px, h_px, avoid_walkable=False)
    _ = ax.set_xticks([])
    _ = ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
