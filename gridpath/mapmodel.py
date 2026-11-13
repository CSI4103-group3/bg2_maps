"""BG2-independent occupancy-grid map model and its JSON intermediate format.

This is the contract between the BG2 extractor (``bg2maps``) and the
pathfinding engine: nothing in ``gridpath`` knows about Infinity Engine file
formats. The on-disk format ("gridpath.map" v1, documented in README.md):

  {
    "format": "gridpath.map", "version": 1,
    "name": str, "width": int, "height": int,
    "cell_size_px": [int, int],          # original pixels per cell (x, y)
    "walkable_rows": [[0|1, ...], ...],  # rows top to bottom
    "weights_rows": null | [[float, ...], ...],  # per-cell cost multipliers
    "source": {...}, "notes": [...]
  }
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FORMAT_NAME = "gridpath.map"
FORMAT_VERSION = 1


@dataclass
class MapModel:
    name: str
    width: int  # cells along x
    height: int  # cells along y
    cell_size_x: int  # original pixels per cell (x)
    cell_size_y: int  # original pixels per cell (y)
    walkable: np.ndarray  # bool, shape (height, width)
    weights: np.ndarray | None = None  # float cost multipliers, same shape
    source: dict[str, object] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.walkable = np.ascontiguousarray(self.walkable, dtype=bool)
        if self.weights is not None:
            self.weights = np.ascontiguousarray(self.weights, dtype=np.float64)
        if self.walkable.shape != (self.height, self.width):
            raise ValueError(
                f"walkable shape {self.walkable.shape} != (height, width)=({self.height}, {self.width})"
            )

    @property
    def map_size_px(self) -> tuple[int, int]:
        return self.width * self.cell_size_x, self.height * self.cell_size_y

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def is_walkable(self, x: int, y: int) -> bool:
        return bool(self.walkable[y, x])

    def cost_into(self, x: int, y: int) -> float:
        """Cost multiplier for stepping into a cell (1.0 when unweighted)."""
        if self.weights is None:
            return 1.0
        return float(self.weights[y, x])

    def line_of_sight(
        self,
        a: tuple[int, int],
        b: tuple[int, int],
        *,
        connectivity: int = 4,
        corner_cutting: bool = False,
    ) -> bool:
        """Whether the straight segment between cells ``a`` and ``b`` is traversable.

        Checks the supercover line — every cell whose interior the segment
        passes through, via exact integer arithmetic (no floats) — and requires
        each of them to be walkable. Where the traversal moves diagonally from
        one cell to the next (the segment crosses a grid vertex), 8-connectivity
        is required and, unless ``corner_cutting`` is set, both cells sharing
        that vertex with the two on the path must be walkable — the same corner
        rule as :meth:`MovementModel.neighbors`. A segment that merely grazes a
        vertex (e.g. slope 1/2) makes only orthogonal moves and needs no corner
        check. Any sloped (non-axis-aligned) segment requires 8-connectivity: a
        4-connected unit would walk a staircase whose length is not the chord,
        so it cannot be represented as one Euclidean segment. Defaults match
        the default :class:`MovementModel`.
        """
        x0, y0 = a
        x1, y1 = b
        if not (self.in_bounds(x0, y0) and self.in_bounds(x1, y1)):
            return False
        if a == b:
            return self.is_walkable(x0, y0)
        dx = x1 - x0
        dy = y1 - y0
        adx, ady = abs(dx), abs(dy)
        walkable = self.walkable
        if adx == 0:  # axis-aligned: pure orthogonal steps
            lo, hi = (y0, y1) if y0 <= y1 else (y1, y0)
            return bool(walkable[lo : hi + 1, x0].all())
        if ady == 0:
            lo, hi = (x0, x1) if x0 <= x1 else (x1, x0)
            return bool(walkable[y0, lo : hi + 1].all())
        if connectivity != 8:
            return False  # a sloped segment needs diagonal moves; see the docstring

        # General case in local coordinates: the segment runs from (0, 0) to
        # (lu, lv) with lu >= lv, where u follows the longer axis — for steep
        # segments the axes are relabelled first so one loop body covers both.
        # In half-cell units cell i spans u in [2i-1, 2i+1) and row r spans v
        # in [2r-1, 2r+1); the line is v*lu = lv*u, so row r is entered in
        # column i exactly when those open intervals overlap — integer
        # comparisons only. A local cell (i, r) sits at global (x0 + su*i,
        # y0 + sv*r); the walk fails fast on the first blocked cell.
        if ady > adx:  # steep segment: u runs along y; relabel axes and transpose
            x0, y0 = y0, x0
            dx, dy = dy, dx
            adx, ady = ady, adx
            walkable = walkable.T  # view, so [row, col] below means [u, v] either way
        lu, lv = adx, ady
        su = 1 if dx > 0 else -1
        sv = 1 if dy > 0 else -1

        prev_last = -2  # sentinel: no previous column yet
        for i in range(lu + 1):
            ulo = max(2 * i - 1, 0)
            uhi = min(2 * i + 1, 2 * lu)
            vlo, vhi = lv * ulo, lv * uhi
            mid_r = (vlo + vhi) // (4 * lu)
            first_r = last_r = -1
            for r in (mid_r - 1, mid_r, mid_r + 1):  # entered rows: at most two of these
                if vlo < lu * (2 * r + 1) and lu * (2 * r - 1) < vhi:
                    if first_r == -1:
                        first_r = r
                    last_r = r
                    if not walkable[y0 + sv * r, x0 + su * i]:
                        return False
            assert first_r != -1  # the segment crosses every column in at least one row
            if (
                prev_last != -2
                and first_r != prev_last  # diagonal transition (i-1, prev_last) -> (i, first_r)
                and not corner_cutting
                and not (
                    walkable[y0 + sv * prev_last, x0 + su * i]
                    and walkable[y0 + sv * first_r, x0 + su * (i - 1)]
                )
            ):
                return False  # diagonal would clip a blocked corner
            prev_last = last_r
        return True

    # -- JSON (de)serialization -------------------------------------------------

    @classmethod
    def from_json(cls, path: str | Path) -> MapModel:  # safe unquoted: PEP 649 lazy annotations (3.14+)
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        if doc.get("format") != FORMAT_NAME or doc.get("version") != FORMAT_VERSION:
            raise ValueError(f"{path}: not a {FORMAT_NAME} v{FORMAT_VERSION} document")
        width, height = int(doc["width"]), int(doc["height"])
        csx, csy = (int(v) for v in doc["cell_size_px"])
        walkable = np.array(doc["walkable_rows"], dtype=bool)
        weights_doc = doc.get("weights_rows")
        weights = np.array(weights_doc, dtype=np.float64) if weights_doc is not None else None
        return cls(
            name=str(doc.get("name", Path(path).stem)),
            width=width,
            height=height,
            cell_size_x=csx,
            cell_size_y=csy,
            walkable=walkable,
            weights=weights,
            source=dict(doc.get("source") or {}),
            notes=list(doc.get("notes") or []),
        )

    def to_json(self, path: str | Path) -> None:
        doc = {
            "format": FORMAT_NAME,
            "version": FORMAT_VERSION,
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "cell_size_px": [self.cell_size_x, self.cell_size_y],
            "walkable_rows": self.walkable.astype(int).tolist(),
            "weights_rows": None if self.weights is None else self.weights.tolist(),
            "source": self.source,
            "notes": self.notes,
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        _ = p.write_text(json.dumps(doc, indent=1), encoding="utf-8")
