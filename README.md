# BG2 Map Pathfinding and Simulation Tool

Extracts area maps from a *Baldur's Gate II (Enhanced Edition)* install, builds a
walkability grid from the game's own search map, and runs pluggable pathfinding
simulations on that grid with metrics and annotated visualizations.

The tool is split into two deliberately separate packages:

```
bg2maps/    BG2-specific extraction (chitin.key, BIFF, ARE/WED/TIS/PVRZ/DXT1, SR search map)
            -> produces the intermediate "gridpath.map" JSON + reference images
gridpath/   BG2-independent pathfinding engine (map format, movement models,
            algorithms, metrics, visualization)
```

Nothing in `gridpath/` knows about Infinity Engine files, and nothing in
`bg2maps/` runs a search. The JSON map document is the contract between them,
so either side can be extended or reused independently (e.g. new agents or new
game sources plug into `gridpath`; other BG2 resource types plug into `bg2maps`).

<p align="center">
<img src="media/images/bioware_is_closing_down.webp" alt="BioWare is closing down" width="300">
</p>

This repo was started on **2026-10-21** — the day BioWare was officially shut
down. A small tribute to the studio behind *Baldur's Gate II*.

## Setup

Python 3.14+ with `numpy`, `pillow`, `matplotlib`. The project uses
[uv](https://docs.astral.sh/uv/) for the virtual environment (interpreter
pinned via `.python-version`); all dependencies are declared in
`pyproject.toml`:

```bash
uv sync --extra dev        # creates .venv: project (editable) + numpy/pillow/matplotlib + pytest/ruff/basedpyright
source .venv/bin/activate  # optional — or just call .venv/bin/python directly
```

(No uv? Fall back to `pip install -e ".[dev]"` — same dependencies.)

### Configuration

An optional `config.toml` in the repo root (copy `config.example.toml`) holds
machine-specific values. Precedence: CLI flag > environment variable > config file.

| key | used by | default when absent |
|---|---|---|
| `[game].install` | bg2maps — BG2 EE install path (read-only; must contain `chitin.key`) | `$BG2_INSTALL`, then none |
| `[paths].maps_dir` | `bg2maps extract-all --out` | `maps/` |
| `[paths].runs_dir` | gridpath run files (`--out <title>`) | `runs/` |

Relative paths in the file resolve against the directory containing it.

## Usage

### Extraction (bg2maps)

```bash
python -m bg2maps list [--prefix AR00]        # version detection + area list
python -m bg2maps info --area AR0022          # WED grid, tile count, SR dims, walkable %
python -m bg2maps extract --area AR0022 --out out/
python -m bg2maps extract-all [--out maps/] [--prefix AR]   # pre-extract every area
```

`extract-all` builds a ready-to-use map cache in a fixed directory (default
`maps/<AREA>/...`), so all areas are already extracted and can be fed straight
to `gridpath`. Areas that fail (missing/unsupported resources) do not abort the
run — they are listed with their error in the JSON summary, which is written to
stdout (`> maps/summary.json`) alongside per-area progress on stderr. Re-running
refreshes the cache. On this install it covers all 423 areas.

A master list of every area (code → name, grid size, extraction status) lives at
`maps/AREAS.md`, grouped by region; regenerate it with
`python scripts/make_area_index.py` after re-extracting.

Each area directory also holds a curated `tags.json` — semantic tags (biome /
type such as `city`, `dungeon`, `forest`, `underdark`, `arena`, plus unique
location names) used to scope comparison studies; areas that cannot be
identified carry a `question` field instead of tags.
`python scripts/make_corpus.py` folds the tags together with computed stats
(walkable density, connected components, diameter, size bucket) into
`maps/corpus.json`, which also feeds the Comps/Tags columns of AREAS.md.

All JSON files are formatted with [prettier](https://prettier.io); run
`scripts/format_json.sh` to reformat everything (or let your editor's
format-on-save handle individual files).

`extract` writes (per area):

| file | contents |
|---|---|
| `out/<AREA>/map.json` | intermediate map format (walkability grid + coordinate mapping) |
| `out/<AREA>/walkable.json` | every walkable cell as `[x, y]` pairs — ready to pick start/goal coordinates from |
| `out/<AREA>/background.png` | reassembled original background (TIS → PVRZ → DXT1) |
| `out/<AREA>/walkability.png` | background with the walkable region overlaid (validation image) |

### Pathfinding (gridpath)

```bash
# pick the cells yourself (invalid/out-of-bounds cells snap to the nearest walkable cell)
python -m gridpath pathfind --map maps/AR0022/map.json --start 5,5 --goal 40,40 \
    --algorithm astar --background maps/AR0022/background.png --out run1

# or let the tool pick: omitting --start/--goal uses the (approximate) furthest
# walkable pair; omitting just one picks the point furthest from the given cell
python -m gridpath pathfind --map maps/AR0022/map.json --out run2

# weighted A*: harder heuristic guidance — fewer expansions, suboptimal but
# bounded within W x the optimum (GemRB ships W = 1.5); W = 0 degenerates to Dijkstra
python -m gridpath pathfind --map maps/AR0022/map.json \
    --heuristic manhattan --inflation 1.5 --out run3w

# draw several routes on one map: every listed algorithm between the same two
# points (--start/--goal), or a fan-out (repeat --goal); omit both for the
# approximate furthest walkable pair; each route gets its own lane so none
# hides another; titled legend (map + connectivity, prettified names) with
# path length + wall time — winning cost/time numbers bolded — placed in the
# least busy corner (one no route passes through), sized to fit without
# touching routes or dominating the map; no white letterboxing around the map.
# Optional static blockers (--blocker, repeatable): every route plans around
# them and they are drawn as dark-red squares; if NO algorithm finds a path,
# only routes.json is written (no image) and the exit code is 2
python -m gridpath multipath --map maps/AR0700/map.json --connectivity 8 \
    --out multi1

# simulate an agent walking between two points around stationary blockers
# (--blocker, repeatable): plans once on the map with blocked cells removed,
# walks one cell per tick, and logs a frame per tick (sim.json) for future
# animation; annotated.png shows the final frame (trajectory + footprints)
python -m gridpath simulate --map maps/AR0022/map.json \
    --blocker 32,35 --connectivity 8 --out sim1

# list every walkable cell of a map (JSON on stdout, or to a file with --out);
# extracted areas already ship a walkable.json, this is handy for other map sources
python -m gridpath walkable --map maps/AR0022/map.json

# generate seeded start/goal pairs in distance buckets (short / medium / long,
# as fractions of the arena diameter from corpus.json); reproducible per seed
python -m gridpath pairs --area AR0022,OH6000 --per-bucket 5 --seed 1 --out pairs.json

python -m gridpath benchmark --map examples/synthetic/map.json \
    --pairs examples/synthetic/pairs.json --algorithms astar,dijkstra,bfs,thetastar --out bench1
# prints the comparison table; writes runs/bench1/results.json

# run the comparison study: entries x connectivity {4,8} over seeded pairs on a
# scoped arena set, repeated --trials times; writes runs/<title>/results.json
python -m gridpath study --areas AR0022,OH6000 --per-bucket 3 --trials 1 --out smoke1
python -m gridpath study --tags city,dungeon --random 10 --seed 7 --out sample10
```

`--out <title>` creates `runs/<title>/` and saves the run files there: for
`pathfind`, `annotated.png` (search visualization) + `route.json` (metrics +
route); for `multipath`, `annotated.png` (colored routes + legend, plus dark-red
squares for any `--blocker` cells) + `routes.json`; for `simulate`,
`annotated.png` (final frame: walked trajectory, start/goal markers, blocker
footprints) + `sim.json` (metrics + per-tick frames — agent position and the
event of each tick: start / step / arrive); for `benchmark`, `results.json`.
When nothing can be drawn (`multipath` with no successful route, failed
`simulate`), only the JSON is written.
The metrics JSON is always printed to stdout, including the start/goal actually
used and a `notes` array when cells were auto-picked or snapped. (`walkable`
and `pairs` take an explicit output file path instead.) Omitting
`--background` makes `pathfind`, `multipath` and `simulate` use
`background.png` next to the map file when present, else a plain dark base.
An existing run title — or output file — is never clobbered silently: reusing
a name fails with an error unless you pass `--force`.

`study` runs the full comparison: every entry (`astar`, `dijkstra`, `bfs`,
`thetastar-lazy`, and `astar+smoothing` — A* post-processed with string pulling) at
both connectivities, on the same seeded pairs of each selected arena, repeated
`--trials` times; add full `thetastar` via `--algorithms` if you want it in the
grid (its line-of-sight checks make full sweeps noticeably slower). It reports mean±stddev of wall time and nodes expanded (path
cost is deterministic and reported once), a per-entry success rate, and splits
pairs into `ok` / `mixed` (found at one connectivity only) / `no_path`
(structural — no algorithm can reach the goal). Scope the arena set with
`--areas`, `--tags` / `--exclude-tags` (combined by intersection), or
`--random N --seed S` (stratified evenly across size classes); `--all` sweeps
the whole corpus. The selected arenas and full config are recorded in
`results.json` for reproducibility. Start with a small scope: Theta* wall time
on large arenas dominates runtime, and `--no-paths` shrinks the output file
for big sweeps.

Algorithms: `astar`, `dijkstra`, `bfs` (BFS is unweighted by design),
`thetastar` — any-angle A* that takes line-of-sight shortcuts to ancestor
cells — and `thetastar-lazy`, GemRB's cheaper variant: at most one line-of-sight
check per candidate (from the current node's parent) with an ordinary grid step
as fallback, so it runs faster on large open arenas at the price of shorter
shortcuts. Theta* paths are lists of waypoints (the visualizer draws them as a
polyline) whose Euclidean segment lengths sum to the path cost.
`astar+smoothing` is a composite entry: plain A* post-processed with string
pulling (`gridpath.smoothing.smooth_path`) into waypoints the same way. All six
names work in `pathfind --algorithm`, `benchmark --algorithms`,
`study --algorithms` and `multipath --algorithms` (whose default list is
`thetastar-lazy, astar, dijkstra, bfs`). In `multipath`, the reported figure
is the geometric length of the returned path for every entry, so BFS (which
optimises step count) stays comparable at conn 8; its search-reported step
count remains in `routes.json` as `path_cost`. Movement: 4- or 8-connected (`--connectivity 8`); with
8-connectivity, diagonals through blocked corners are disallowed unless the
movement model allows corner cutting. A*'s heuristic is pluggable:
`--heuristic manhattan|octile|euclidean` (default `auto`: manhattan at conn 4,
octile at conn 8) and `--inflation W` for weighted A* — W > 1 guides harder
(fewer expansions) but returns a suboptimal path bounded within W x the
optimum; W = 0 degenerates to Dijkstra. The flags apply to the A* entries
(dijkstra, bfs and Theta* are unaffected); `study` records both in its results
config.

Metrics per run: path cost/length, nodes expanded, wall time, peak Python
memory (tracemalloc), success/failure with an explicit error message.

### Interactive viewer

```bash
python -m gridpath serve [--port 8321] [--no-browser]
```

Starts a small local web server (stdlib only — no extra dependency) and opens
the interactive HTML viewer at `http://127.0.0.1:8321/`. The app is a
self-contained single page in `gridpath/web/` (no build step, no CDN — works
offline):

- **Browser view** — every area from `maps/corpus.json` as thumbnail cards
  (lazy-loaded; previews cached in `maps/.thumbs/`), filterable by code / name
  / tag text, size class, and tag chips.
- **Map view** — the background with a toggleable walkability overlay on a
  pannable/zoomable canvas. Hovering shows the cell coordinate and its
  walkability; click to place start/goal (buttons or keys 1/2/3), right-click
  removes a blocker, and dragging in Blocker mode paints walls.
- **Run** — any subset of the six algorithms between the chosen endpoints with
  the selected connectivity / heuristic / inflation. Routes are drawn with the
  CLI's colors, and the results table shows length / time / nodes with
  display-precision ties bolded (the same rule as the `multipath` legend).
  "Auto-pick endpoints" uses the same furthest-connected-pair logic as the CLI.
- **Save run** — writes `runs/<title>/routes.json` + `annotated.png` through
  the same code path as `multipath --out`, so browser experiments become real
  report artifacts (an existing title is never clobbered without confirming).

Searches run server-side with `find_path` on the `ObstacleWorld` effective map,
so viewer numbers match the CLI exactly.

## Intermediate map format (`gridpath.map` v1)

```json
{
  "format": "gridpath.map", "version": 1,
  "name": "AR0022",
  "width": 64, "height": 64,              // cells (x, y)
  "cell_size_px": [16, 12],               // original pixels per cell
  "walkable_rows": [[0, 1, ...], ...],    // rows top to bottom, 0/1
  "weights_rows": null,                    // optional per-cell cost multipliers
  "source": { "...extraction provenance..." },
  "notes": ["...data caveats..."]
}
```

Coordinate mapping (original ↔ simulation): cell `(cx, cy)` covers original
pixels `[cx*16, cx*16+15] x [cy*12, cy*12+11]`; cell centre is
`(cx*16+8, cy*12+6)`. The search map dimensions follow
`round(map_width_px/16) x round(map_height_px/12)` (verified on multiple areas).

## Walkability model and its limits

Walkability comes from the area's **search map** (`<AREA>SR.BMP`), the coarse
obstacle/cost map the engine itself uses for pathfinding. Each pixel is a value
0-15 with fixed semantics (BG2 column of NearInfinity's `SEARCH_MAP_INFO`,
mirrored in `bg2maps/searchmap.py`): obstacles/walls/roof are blocked; dirt,
wood, stone, carpet, walkable water, grass and worldmap exits are passable.

Known limitations (documented rather than silently papered over):

- The SR map is coarse (16x12 px per cell) and static: doors, containers,
  actors and projectiles can change effective walkability at runtime. Cells
  derived from it should be treated as "known walkable/blocked by the engine's
  static data", not as ground truth for every in-game situation.
- Only **BG2 EE PVRZ backgrounds** render. Legacy (original BG2) palette TIS
  files and non-DXT1 PVR pixel formats raise an explicit
  `UnsupportedFormatError` / are reported per-page instead of guessing.
- Empty background tiles (`page == -1` in the TIS table) are part of the format
  and render black; surplus tiles beyond the WED grid (seen in AR0011, AR1401)
  are ignored with a warning.
- `weights_rows` is supported by the engine but BG2 extraction currently emits
  `null` (SR gives walkability, not per-cell cost); the synthetic example
  demonstrates weighted runs.
- Memory metric is tracemalloc peak of Python-level allocations during the
  search; it excludes C-level allocations outside numpy's traced buffers.

## Tests

```bash
pytest            # unit tests run anywhere; BG2 integration tests auto-skip
                  # when no install is found (set $BG2_INSTALL to enable)
```

Coverage: DXT1 decode (hand-computed blocks, both color modes, cropping),
PVRZ container, synthetic chitin.key/BIFF parsing, resource store, SR search
map round-trip + coordinate model, map JSON round-trip, algorithm correctness
(A*/Dijkstra/BFS agreement on a maze, weighted optimality, corner-cutting rule,
failure cases), and end-to-end extraction + pathfinding on real areas AR0022
and OH8000.

## Example dataset

- `examples/synthetic/` — small reproducible map + start/goal pairs that needs
  no game install (regenerate with `python examples/make_synthetic.py`).
- `examples/AR0022/` — extracted real-data artifacts for area AR0022
  (map.json, background.png, walkability.png), produced by the CLI; regenerate
  with `python -m bg2maps extract --area AR0022 --out examples`.

## References / provenance

File-format details were cross-checked against the real install and against
[NearInfinity](https://github.com/Argent77/NearInfinity) (key/BIFF readers,
`AreResource`, `WedResource`, `TisDecoder`/`TisV2Decoder`, `PvrInfo`,
`ViewerConstants.SEARCH_MAP_INFO`). The game install is used strictly read-only.
