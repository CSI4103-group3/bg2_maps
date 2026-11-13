# .references/

Read-only reference checkouts used during development. They are **not** part of
the build or the test suite — everything in `bg2maps/` and `gridpath/` is
self-contained. The clones themselves are gitignored; re-clone from GitHub if
missing.

- [`NearInfinity/`](https://github.com/Argent77/NearInfinity) — Infinity Engine
  file-format reference. Used to decode `chitin.key`, BIFF V1, and ARE layouts
  (`Keyfile.java`, `BIFFReader.java`, `AreResource.java`), and as the source of
  the searchmap category semantics (`ViewerConstants.SEARCH_MAP_INFO`).
- [`gemrb/`](https://github.com/gemrb/gemrb) — open-source reimplementation of
  the Infinity Engine. Its pathfinder (`gemrb/core/PathFinder.cpp`) implements
  lazy Theta* (Daniel et al., 2010) with a post-search straightening pass — the
  design reference for `gridpath`'s `thetastar` algorithm and string-pulling
  smoothing, and a citation source for the study report.
