"""Generate ``maps/AREAS.md`` — the master list of all areas (code, name, grid, status).

Inputs:
  maps/summary.json     extract-all run summary (ok + failures)
  maps/area_names.json  area code -> display name (from the BG2 wiki)
  maps/corpus.json      optional; when present, adds Comps and Tags columns

Run:  python scripts/make_area_index.py

Re-run after every ``bg2maps extract-all`` so the status column stays current.
"""

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
MAPS = ROOT / "maps"

# Region labels keyed by the first four characters of the area code. Codes whose
# prefix is not listed fall back to a neutral "unlisted" label rather than a guess.
GROUP_LABELS: dict[str, str] = {
    "AR00": "Candlekeep, Tutorial & Intro",
    "AR02": "Pit of the Faithless (Baldur's Gate undercity)",
    "AR03": "Baldur's Gate — Docks District",
    "AR04": "Baldur's Gate — Slums",
    "AR05": "Baldur's Gate — Bridge District",
    "AR06": "Irenicus' Dungeon & Kalah's Circus (Baldur's Gate)",
    "AR07": "Waukeen's Promenade (Baldur's Gate)",
    "AR08": "Graveyard (Baldur's Gate)",
    "AR09": "Temple District (Baldur's Gate)",
    "AR10": "Government District (Baldur's Gate)",
    "AR11": "Umar Hills",
    "AR12": "Windspear Hills",
    "AR13": "de'Arnise Hold",
    "AR14": "Temple Ruins & Shadow Dragon Lair",
    "AR15": "Spellhold",
    "AR16": "Brynnlaw",
    "AR17": "Small Teeth Pass",
    "AR18": "North Forest",
    "AR19": "Druid Grove",
    "AR20": "Trademeet",
    "AR21": "Underdark — Southern Tunnels",
    "AR22": "Ust Natha",
    "AR23": "Sahuagin City",
    "AR24": "Underdark — Eastern & Western Tunnels",
    "AR25": "Elven Temple (Underdark exit)",
    "AR26": "Forest of Tethyr",
    "AR27": "Tethyr (unlisted on wiki)",
    "AR28": "Suldanessellar",
    "AR29": "The Abyss (Sarevok)",
    "AR30": "Watcher's Keep",
    "AR40": "Spirit Heads (Sarevok)",
    "AR45": "Pocket Plane",
    "AR50": "Saradush",
    "AR52": "Fire Giants & Yaga-Shura",
    "AR55": "Amkethran",
    "AR60": "Abazigal's Lair (Throne of Bhaal)",
    "AR61": "Sendai's Lair (Throne of Bhaal)",
    "AR62": "The Throne of Bhaal",
    "AR63": "Oasis in Tethyr",
    "AR64": "River Area",
    "OH40": "Rasaad's Balcony",
    "OH41": "Rasaad's Balcony",
    "OH42": "Rasaad's Balcony",
    "OH50": "Dorn's Keep",
    "OH51": "Dorn's Keep",
    "OH52": "Dorn's Keep",
    "OH53": "Dorn's Keep",
    "OH54": "Dorn's Keep",
    "OH55": "Dorn's Keep",
    "OH60": "Neera's Estate & The Black Pits",
    "OH61": "Neera's Estate & The Black Pits",
    "OH62": "Neera's Estate & The Black Pits",
    "OH63": "Neera's Estate & The Black Pits",
    "OH64": "Neera's Estate & The Black Pits",
    "OH65": "Neera's Estate & The Black Pits",
    "OH70": "Hexxat's Maze",
    "OH71": "Hexxat's Maze",
    "OH72": "Hexxat's Maze",
    "OH73": "Hexxat's Maze",
    "OH80": "Gladiators of Thay arenas",
    "OH81": "Gladiators of Thay arenas",
    "OH82": "Gladiators of Thay arenas",
    "OH83": "Gladiators of Thay arenas",
    "OH84": "Gladiators of Thay arenas",
    "OH90": "Gladiators of Thay arenas",
    "OH91": "Gladiators of Thay arenas",
}

TABLE_HEADER = "| Area | Name | Grid (cells) | Walkable | Status |\n|---|---|---|---|---|"
TABLE_HEADER_CORPUS = (
    "| Area | Name | Grid (cells) | Walkable | Comps | Tags | Status |\n"
    "|---|---|---|---|---|---|---|"
)


def group_label(code: str) -> str:
    return GROUP_LABELS.get(code[:4], f"{code[:4]}xx (unlisted on wiki)")


def md_escape(text: str) -> str:
    return text.replace("|", "\\|")


def main() -> None:
    summary = json.loads((MAPS / "summary.json").read_text(encoding="utf-8"))
    raw_names = json.loads((MAPS / "area_names.json").read_text(encoding="utf-8"))
    names = {k: v for k, v in raw_names.items() if not k.startswith("_")}

    corpus_path = MAPS / "corpus.json"
    corpus: dict[str, Any] = {}
    if corpus_path.is_file():
        corpus = json.loads(corpus_path.read_text(encoding="utf-8"))["areas"]
    header = TABLE_HEADER_CORPUS if corpus else TABLE_HEADER

    ok: dict[str, Any] = {e["area"]: e for e in summary["ok"]}
    failed: dict[str, Any] = {f["area"]: f for f in summary["failures"]}
    codes = sorted(ok | failed)
    unnamed = [c for c in codes if c not in names]

    lines: list[str] = [
        "# BG2 Area Master List",
        "",
        (f"{len(codes)} areas in chitin.key — {len(ok)} extracted into this directory, "
         f"{len(failed)} failed (reasons in the Status column and `summary.json`)."),
        "",
        (
            "Names from the [BG2 wiki — Areas]"
            "(https://baldursgate.fandom.com/wiki/Areas_(Baldur's_Gate_II)) "
            "(fetched 2026-10-21, stored in `area_names.json`); areas the wiki does not name "
            "are marked as such."
        ),
        "",
    ]
    if corpus:
        lines += [
            (
                "`Comps` = number of 4-connected walkable components (>1 means some points are "
                "structurally unreachable from others); `Tags` come from the curated "
                "`maps/<AREA>/tags.json` files (\"unsure\" = pending review). Both are generated "
                "by `scripts/make_corpus.py` into `corpus.json`."
            ),
            "",
        ]
    lines += [
        ("Generated by `scripts/make_area_index.py` from `summary.json` + `area_names.json`"
         + (" + `corpus.json`" if corpus else "") + "; re-run it after every `bg2maps extract-all`."),
        "",
    ]

    current_group: str | None = None
    for code in codes:
        label = group_label(code)
        if label != current_group:
            if current_group is not None:
                lines.append("")  # blank line separates tables from the next heading
            lines += [f"## {label}", "", header]
            current_group = label
        name = names.get(code, "*not listed on wiki*")
        if code in ok:
            w, h = ok[code]["cells"]
            grid = f"{w}×{h}"  # noqa: RUF001 - multiplication sign is intentional here
            row = (
                f"| [{code}]({code}/map.json) | {md_escape(name)} | {grid} "
                f"| {ok[code]['walkable_pct']}%"
            )
            status = "ok"
        else:
            err = md_escape(failed[code]["error"])
            if len(err) > 70:
                err = err[:67] + "..."
            row = f"| {code} | {md_escape(name)} | — | —"
            status = f"failed — {err}"
        if corpus:
            c = corpus.get(code, {})
            comps = str(c.get("components_4", "?"))
            tags = ", ".join(c.get("tags", []))
            if c.get("unsure_tags"):
                tags = f"{tags} (unsure)" if tags else "unsure"
            row += f" | {comps} | {md_escape(tags)}"
        row += f" | {status} |"
        lines.append(row)
    lines.append("")

    _ = (MAPS / "AREAS.md").write_text("\n".join(lines), encoding="utf-8")
    print(
        (  # noqa: UP034 - parens keep implicit concatenation explicit for the type checker
            f"wrote {MAPS / 'AREAS.md'}: {len(codes)} areas, {len(set(names) & set(codes))} named, "
            f"{len(unnamed)} unnamed ({', '.join(unnamed)})"
        )
    )


if __name__ == "__main__":
    main()
