"""Interactive HTML map viewer: a local HTTP server over the ``maps/`` cache.

``gridpath serve`` starts a small stdlib HTTP server that serves the
self-contained single-page app in ``gridpath/web/`` (no build step, no CDN —
works offline) plus a JSON API built on the same engine calls the CLI uses:
searches run :func:`find_path` against an :class:`ObstacleWorld` effective map,
so browser numbers match the CLI exactly.

Endpoints:
  GET  /                          the app (index.html, app.js, style.css)
  GET  /api/areas                 corpus area list for the browser view
  GET  /api/area/<CODE>           raw map.json document + corpus metadata
  GET  /api/algorithms            known algorithms, display names, heuristics
  GET  /media/<CODE>/background.png   full-resolution background, from disk
  GET  /media/<CODE>/thumb.png        downscaled preview (cached in maps/.thumbs/)
  GET  /theme.mp3                     looping theme music (media/audio/), for the top bar
  POST /api/search                run the selected algorithms between two cells
  POST /api/autopick              furthest connected pair for missing endpoints
  POST /api/save                  write runs/<title>/routes.json + annotated.png
"""

import json
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from PIL import Image

from .algorithms import KNOWN_ALGORITHMS, find_path
from .heuristics import HEURISTICS
from .mapmodel import MapModel
from .movement import MovementModel
from .obstacles import Blocker, ObstacleWorld
from .select import farthest_pair, farthest_point
from .smoothing import waypoint_cost
from .visualize import (
    ROUTE_COLORS,
    ROUTE_LINESTYLES,
    annotate_multi_search,
    display_name,
    display_ties,
    render_map,
    route_label,
)

WEB_DIR = Path(__file__).resolve().parent / "web"
MEDIA_DIR = Path(__file__).resolve().parent.parent / "media"

#: Looping theme music for the top bar; a missing file degrades to a 404 and
#: the client disables its toggle button.
THEME_FILE = MEDIA_DIR / "audio" / "shadows_of_amn_theme.mp3"

#: Area codes are short uppercase alphanumerics (AR0022, OH6000, ...). Anything
#: else is rejected before it can touch the filesystem — no path traversal.
_CODE_RE = re.compile(r"^[A-Z0-9]{2,16}$")

#: Default algorithm set for the viewer's Run button (same as `multipath`).
DEFAULT_ALGORITHMS: tuple[str, ...] = ("thetastar-lazy", "astar", "dijkstra", "bfs")


class ViewerState:
    """Shared server state: directories plus a per-code MapModel cache."""

    def __init__(self, maps_dir: Path, runs_dir: Path) -> None:
        self.maps_dir = maps_dir
        self.runs_dir = runs_dir
        self._maps: dict[str, MapModel] = {}
        self._lock = threading.Lock()

    def corpus(self) -> dict[str, object]:
        path = self.maps_dir / "corpus.json"
        if not path.is_file():
            raise ValueError(f"missing {path}; run scripts/make_corpus.py first")
        doc = json.loads(path.read_text(encoding="utf-8"))
        areas = doc.get("areas")
        if not isinstance(areas, dict):
            raise ValueError(f"{path}: no 'areas' object")
        return areas

    def map(self, code: str) -> MapModel:
        with self._lock:
            cached = self._maps.get(code)
            if cached is None:
                cached = MapModel.from_json(self.maps_dir / code / "map.json")
                self._maps[code] = cached
            return cached

    def thumb(self, code: str, width: int) -> Path:
        """Downscaled background preview, cached as maps/.thumbs/<CODE>_<width>.png."""
        cache_dir = self.maps_dir / ".thumbs"
        out = cache_dir / f"{code}_{width}.png"
        if not out.exists():
            img = Image.open(self.maps_dir / code / "background.png").convert("RGB")
            ratio = width / float(img.width)
            resized = img.resize((width, max(1, round(img.height * ratio))), Image.Resampling.LANCZOS)
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.name + ".tmp")
            resized.save(tmp, format="PNG")  # .tmp suffix hides the real extension from PIL
            tmp.replace(out)  # atomic: concurrent requests never see a half-written file
        return out


def _check_code(code: str) -> None:
    if not _CODE_RE.match(code):
        raise ValueError(f"unknown area code {code!r}")


def _cell(value: object, label: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"expected an [x, y] cell for {label}, got {value!r}")
    x, y = value
    return int(x), int(y)


def _int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"expected an integer for {label}, got {value!r}")
    return int(value)


def _num(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"expected a number for {label}, got {value!r}")
    return float(value)


def _resolve_endpoints(
    m: MapModel,
    start_raw: object,
    goal_raw: object,
    connectivity: int,
    notes: list[str],
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Fill in missing endpoints from the furthest connected walkable points.

    Mirrors the CLI behaviour: auto-picks happen on the original map (blockers
    only affect the search itself), so a blocked auto pair surfaces as a normal
    no-path result rather than an endpoint error.
    """
    start = None if start_raw is None else _cell(start_raw, "start")
    goal = None if goal_raw is None else _cell(goal_raw, "goal")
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
    assert start is not None  # every combination resolved above
    assert goal is not None
    return start, goal


def api_areas(state: ViewerState) -> dict[str, Any]:
    areas: list[dict[str, object]] = []
    for code, meta in state.corpus().items():
        if not isinstance(meta, dict):
            continue
        areas.append(
            {
                "code": code,
                "name": str(meta.get("name", code)),
                "grid": meta.get("grid"),
                "walkable_pct": meta.get("walkable_pct"),
                "size": meta.get("size"),
                "tags": list(meta.get("tags") or []),
            }
        )
    areas.sort(key=lambda a: str(a["code"]))
    return {"areas": areas}


def api_area(state: ViewerState, code: str) -> dict[str, Any]:
    _check_code(code)
    map_path = state.maps_dir / code / "map.json"
    if not map_path.is_file():
        raise FileNotFoundError(map_path)
    doc = json.loads(map_path.read_text(encoding="utf-8"))
    meta = state.corpus().get(code)
    return {"code": code, "map": doc, "meta": meta if isinstance(meta, dict) else {}}


def api_algorithms() -> dict[str, Any]:
    return {
        "algorithms": list(KNOWN_ALGORITHMS),
        "display_names": {a: display_name(a) for a in KNOWN_ALGORITHMS},
        "heuristics": ["auto", *HEURISTICS],
        "defaults": list(DEFAULT_ALGORITHMS),
    }


def api_autopick(state: ViewerState, body: dict[str, object]) -> dict[str, Any]:
    code = str(body.get("code", ""))
    _check_code(code)
    m = state.map(code)
    connectivity = _int(body.get("connectivity", 8), "connectivity")
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")
    notes: list[str] = []
    start, goal = _resolve_endpoints(m, body.get("start"), body.get("goal"), connectivity, notes)
    return {"start": list(start), "goal": list(goal), "connectivity": connectivity, "notes": notes}


def api_search(state: ViewerState, body: dict[str, object]) -> dict[str, Any]:
    code = str(body.get("code", ""))
    _check_code(code)
    m = state.map(code)

    connectivity = _int(body.get("connectivity", 8), "connectivity")
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")
    heuristic = str(body.get("heuristic", "auto"))
    if heuristic not in ("auto", *HEURISTICS):
        raise ValueError(f"unknown heuristic {heuristic!r} (use auto or one of {', '.join(HEURISTICS)})")
    inflation = _num(body.get("inflation", 1.0), "inflation")
    if inflation <= 0:
        raise ValueError(f"inflation must be positive, got {inflation}")
    raw_algorithms = body.get("algorithms")
    if not isinstance(raw_algorithms, list) or not raw_algorithms:
        raise ValueError("algorithms must be a non-empty list")
    algorithms = [str(a) for a in raw_algorithms]
    unknown = [a for a in algorithms if a not in KNOWN_ALGORITHMS]
    if unknown:
        raise ValueError(
            f"unknown algorithm(s): {', '.join(unknown)}; use one of {', '.join(KNOWN_ALGORITHMS)}"
        )

    # Optional per-step expansion log (search-process animation in the browser).
    include_expansion = bool(body.get("expansion", False))

    raw_blockers = body.get("blockers") or []
    if not isinstance(raw_blockers, list):
        raise ValueError(f"expected a list of [x, y] cells for blockers, got {raw_blockers!r}")
    blocker_cells = [_cell(raw, "blocker") for raw in raw_blockers]
    blockers = [Blocker(id=f"b{i + 1}", cells=(c,)) for i, c in enumerate(blocker_cells)]
    plan_map = ObstacleWorld(m, blockers).effective_map() if blockers else m

    notes: list[str] = []
    start, goal = _resolve_endpoints(m, body.get("start"), body.get("goal"), connectivity, notes)
    mv = MovementModel(connectivity=connectivity, heuristic_name=heuristic, inflation=inflation)

    routes_doc: list[dict[str, object]] = []
    for algo in algorithms:
        r = find_path(plan_map, start, goal, algorithm=algo, movement=mv)
        row: dict[str, object] = {"algorithm": algo, "success": r.success}
        if r.success:
            # Geometric length of the returned path — one measure for every
            # entry (BFS optimises step count, so its search cost is not
            # comparable at conn 8; that one stays in path_cost).
            row["path"] = [list(c) for c in r.path]
            row["path_cost"] = r.path_cost
            row["path_length"] = waypoint_cost(r.path)
            row["nodes_expanded"] = r.nodes_expanded
            row["wall_time_ms"] = r.wall_time_s * 1000.0
            if include_expansion:
                # Cells in expansion order — the browser replays this to animate
                # the search (frontier is derived client-side from neighbours).
                row["expansion"] = [list(c) for c in r.explored]
        else:
            row["error"] = r.error
        routes_doc.append(row)

    doc: dict[str, object] = {
        "code": code,
        "start": list(start),
        "goal": list(goal),
        "connectivity": connectivity,
        "heuristic": heuristic,
        "inflation": inflation,
        "algorithms": algorithms,
        "blockers": [list(c) for c in blocker_cells],
        "routes": routes_doc,
    }
    if notes:
        doc["notes"] = notes
    return doc


def api_save(state: ViewerState, body: dict[str, object]) -> dict[str, Any]:
    """Persist a search result like `multipath --out`: routes.json + annotated.png."""
    title = str(body.get("title", "")).strip()
    if not title or any(ch in title for ch in "/\\\0") or title in (".", ".."):
        raise ValueError(f"invalid run title {title!r}")
    force = bool(body.get("force", False))
    doc = body.get("doc")
    if not isinstance(doc, dict):
        raise ValueError("doc must be the /api/search response object")
    code = str(doc.get("code", ""))
    _check_code(code)
    m = state.map(code)

    run_dir = state.runs_dir / title
    if run_dir.exists() and not force:
        raise FileExistsError(f"{run_dir} already exists; send force=true to overwrite")
    run_dir.mkdir(parents=True, exist_ok=force)
    _ = (run_dir / "routes.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")

    start = _cell(doc.get("start"), "start")
    connectivity = int(doc.get("connectivity", 8))
    blocker_cells = [_cell(c, "blocker") for c in doc.get("blockers") or []]
    routes_raw = doc.get("routes")
    if not isinstance(routes_raw, list):
        raise ValueError("doc.routes must be a list")

    specs: list[tuple[list[tuple[int, int]], str, str, str]] = []
    measured: list[tuple[int, str, float, float]] = []  # (spec index, name, length, time_ms)
    for i, raw in enumerate(routes_raw):
        if not isinstance(raw, dict) or not raw.get("success"):
            continue
        algo = str(raw.get("algorithm", f"route {i + 1}"))
        path = [_cell(c, "path cell") for c in raw.get("path") or []]
        length = float(raw.get("path_length", 0.0))
        time_ms = float(raw.get("wall_time_ms", 0.0))
        name_part = display_name(algo)
        color = ROUTE_COLORS[i % len(ROUTE_COLORS)]
        specs.append((path, color, ROUTE_LINESTYLES[0], route_label(name_part, "", length, time_ms)))
        measured.append((len(specs) - 1, name_part, length, time_ms))

    if measured:
        # Bold every entry whose DISPLAYED value ties for best — same rule as
        # the CLI legend (length to one decimal, time to whole ms).
        bold_cost = display_ties([t[2] for t in measured], ".1f")
        bold_time = display_ties([t[3] for t in measured], ".0f")
        for i, (idx, name_part, length, time_ms) in enumerate(measured):
            path, color, style, _label = specs[idx]
            label = route_label(
                name_part, "", length, time_ms, bold_cost=bold_cost[i], bold_time=bold_time[i]
            )
            specs[idx] = (path, color, style, label)

    if specs:
        bg_path = state.maps_dir / code / "background.png"
        base = render_map(m, background=bg_path if bg_path.is_file() else None)
        annotate_multi_search(
            m,
            base,
            start,
            specs,
            run_dir / "annotated.png",
            title=f"{m.name} (conn {connectivity})",
            static_cells=tuple(blocker_cells),
        )
    return {"saved": str(run_dir)}


def make_handler(state: ViewerState) -> type[BaseHTTPRequestHandler]:
    """Build the request handler class with ``state`` bound via closure."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "gridpath-viewer/1"
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            del format, args  # keep the terminal quiet; problems surface as HTTP status codes

        # -- responses ---------------------------------------------------------

        def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")  # local dev tool: never serve stale assets
            self.end_headers()
            self.wfile.write(data)

        def _json(self, payload: object) -> None:
            self._send_bytes(200, "application/json; charset=utf-8", json.dumps(payload).encode("utf-8"))

        def _error(self, status: int, message: str) -> None:
            self._send_bytes(
                status, "application/json; charset=utf-8", json.dumps({"error": message}).encode("utf-8")
            )

        def _file(self, path: Path, content_type: str) -> None:
            if not path.is_file():
                self._error(404, f"missing {path.name}")
                return
            data = path.read_bytes()
            # Media seeking (audio/video) issues Range requests; without 206
            # support the browser restarts the resource from byte 0 on every
            # seek. Single "bytes=start-end" only — anything else gets the file.
            m = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range") or "")
            if not m:
                self._send_bytes(200, content_type, data)
                return
            start = int(m.group(1))
            end = min(int(m.group(2)), len(data) - 1) if m.group(2) else len(data) - 1
            if start >= len(data) or start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(data)}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            chunk = data[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(chunk)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(chunk)

        # -- routing -----------------------------------------------------------

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            try:
                if path in ("/", "/index.html"):
                    self._file(WEB_DIR / "index.html", "text/html; charset=utf-8")
                elif path == "/app.js":
                    self._file(WEB_DIR / "app.js", "text/javascript; charset=utf-8")
                elif path == "/style.css":
                    self._file(WEB_DIR / "style.css", "text/css; charset=utf-8")
                elif path == "/api/areas":
                    self._json(api_areas(state))
                elif path.startswith("/api/area/"):
                    self._json(api_area(state, path.removeprefix("/api/area/")))
                elif path == "/api/algorithms":
                    self._json(api_algorithms())
                elif path == "/theme.mp3":
                    self._file(THEME_FILE, "audio/mpeg")
                else:
                    self._media(path)
            except (ValueError, KeyError, TypeError) as exc:
                self._error(400, str(exc))
            except FileNotFoundError as exc:
                self._error(404, str(exc))
            except Exception as exc:  # last-resort guard for a local dev server
                self._error(500, f"internal error: {exc}")

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as exc:
                self._error(400, f"invalid JSON body: {exc}")
                return
            if not isinstance(body, dict):
                self._error(400, "expected a JSON object")
                return
            path = urlparse(self.path).path
            try:
                if path == "/api/search":
                    out = api_search(state, body)
                elif path == "/api/autopick":
                    out = api_autopick(state, body)
                elif path == "/api/save":
                    out = api_save(state, body)
                else:
                    self._error(404, "not found")
                    return
            except (ValueError, KeyError, TypeError) as exc:
                self._error(400, str(exc))
                return
            except FileNotFoundError as exc:
                self._error(404, str(exc))
                return
            except FileExistsError as exc:
                self._error(409, str(exc))
                return
            except Exception as exc:  # last-resort guard for a local dev server
                self._error(500, f"internal error: {exc}")
                return
            self._json(out)

        def _media(self, path: str) -> None:
            match = re.match(r"^/media/([^/]+)/(background\.png|thumb\.png)$", path)
            if not match:
                self._error(404, "not found")
                return
            code, kind = match.group(1), match.group(2)
            try:
                if not _CODE_RE.match(code):
                    raise ValueError(f"unknown area code {code!r}")
                if kind == "background.png":
                    self._file(state.maps_dir / code / "background.png", "image/png")
                else:
                    query = parse_qs(urlparse(self.path).query)
                    width = int(query.get("w", ["360"])[0])
                    if not 16 <= width <= 2048:
                        raise ValueError(f"thumb width must be 16..2048, got {width}")
                    self._file(state.thumb(code, width), "image/png")
            except (ValueError, FileNotFoundError) as exc:
                self._error(400 if isinstance(exc, ValueError) else 404, str(exc))

    return Handler


class _ViewerHTTPServer(ThreadingHTTPServer):
    daemon_threads = True  # leftover handler threads must not block Ctrl+C shutdown


def create_server(state: ViewerState, host: str = "127.0.0.1", port: int = 8321) -> _ViewerHTTPServer:
    return _ViewerHTTPServer((host, port), make_handler(state))


def serve_viewer(
    host: str,
    port: int,
    maps_dir: Path,
    runs_dir: Path,
    open_browser: bool = True,
) -> int:
    """Start the viewer and block until Ctrl+C. Returns the process exit code."""
    if not (maps_dir / "corpus.json").is_file():
        raise ValueError(f"missing {maps_dir / 'corpus.json'}; run scripts/make_corpus.py first")
    server = create_server(ViewerState(maps_dir, runs_dir), host, port)
    url = f"http://{host}:{port}/"
    print(f"gridpath viewer: serving {maps_dir} at {url}")
    print("press Ctrl+C to stop")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0
