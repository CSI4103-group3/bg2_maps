"""Generate the small reproducible example dataset (no BG2 install needed).

Run:  python examples/make_synthetic.py
Writes: examples/synthetic/map.json, examples/synthetic/pairs.json
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root

import numpy as np

from gridpath.mapmodel import MapModel


def main() -> None:
    w, h = 48, 32
    walkable = np.ones((h, w), dtype=bool)

    # Wall segments (vertical/horizontal lines of blocked cells).
    for (x0, y0, x1, y1) in [(8, 4, 8, 20), (20, 8, 20, 26), (32, 4, 32, 14), (12, 24, 30, 24)]:
        if x0 == x1:
            walkable[min(y0, y1) : max(y0, y1) + 1, x0] = False
        else:
            walkable[y0, min(x0, x1) : max(x0, x1) + 1] = False

    # A pond of blocked cells in the top-right.
    yy, xx = np.ogrid[:h, :w]
    walkable[((xx - 40) ** 2 + (yy - 8) ** 2) <= 9] = False

    # A "swamp" band: walkable but costly.
    weights = np.ones((h, w))
    weights[:, 16:18] = 3.0

    m = MapModel(
        "synthetic",
        w,
        h,
        16,
        12,
        walkable,
        weights,
        source={"game": "none (synthetic example)"},
        notes=["wall segments + pond; swamp band x=16..17 costs 3x"],
    )
    out = Path(__file__).parent / "synthetic"
    out.mkdir(exist_ok=True)
    m.to_json(out / "map.json")

    pairs = {
        "pairs": [
            {"id": "across", "start": [2, 2], "goal": [45, 28]},
            {"id": "around-pond", "start": [36, 8], "goal": [45, 8]},
            {"id": "swamp-crossing", "start": [10, 16], "goal": [24, 16]},
        ]
    }
    _ = (out / "pairs.json").write_text(json.dumps(pairs, indent=1), encoding="utf-8")
    print(f"wrote {out / 'map.json'} and {out / 'pairs.json'}")


if __name__ == "__main__":
    main()
