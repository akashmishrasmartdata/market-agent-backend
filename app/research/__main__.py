"""
P3 research from the shell (it trades nothing and changes nothing in the agent):

  python -m app.research import <p3_data.zip | folder> <dest> <todo.json> [--actions corporate_actions.csv]
      check and import the outside kit's bars (untrusted files) into <dest>; prints the quality summary
  python -m app.research quality <dest>
      the quality summary again (per symbol in <dest>/quality.json)
  python -m app.research run <dest> <out> [--kind stocks|index] [--workers 4] [--limit N] [--engineering] [--legacy] [--scan <scan.npz>]
      the whole research: discovery, significance, models, candidates, portfolio, baselines, verdict
      (--legacy: <dest> is the 2026 5-minute cache; --engineering: periods moved onto 2026 to check the engines, NOT a result)
  python -m app.research forward <dest> <frozen folder>
      the frozen candidate on forward bars (18 Dec 2026 on) only
"""

from __future__ import annotations

import json
import sys

from . import store as S


def _opt(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def main(argv) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd = argv[0]
    if cmd == "import":
        src, dest, todo = argv[1], argv[2], argv[3]
        with open(todo, encoding="utf-8") as f:
            symbols = json.load(f)
        summary = S.import_p3(src, dest, symbols, _opt(argv, "--actions"))
        print(json.dumps(summary, indent=1))
        return 0 if summary["symbols"] else 1
    if cmd == "quality":
        q = json.loads(open(f"{argv[1]}/quality.json", encoding="utf-8").read())
        print(json.dumps(q["summary"], indent=1))
        bad = {s: v.get("status") for s, v in q["symbols"].items() if v.get("status") not in ("ok", None)}
        print(f"not ok: {len(bad)}", json.dumps(dict(list(bad.items())[:40])))
        return 0
    if cmd == "run":
        from . import pipeline
        rep = pipeline.run(argv[1], argv[2], kind=_opt(argv, "--kind", "stocks"), workers=int(_opt(argv, "--workers", 4)),
                           engineering="--engineering" in argv, legacy="--legacy" in argv,
                           limit=int(_opt(argv, "--limit")) if _opt(argv, "--limit") else None, scan_file=_opt(argv, "--scan"))
        print(rep["verdict"])
        return 0
    if cmd == "forward":
        from app.trading.discovery import sectors_of

        from . import forward as FW
        st = S.Store(argv[1])
        fz = FW.Frozen(argv[2])
        syms = st.symbols(fz.spec.get("kind", "stocks")) if fz.spec.get("kind", "stocks") == "stocks" else ["^NSEI", "^NSEBANK"]
        ts = FW.forward_trades(st, fz, syms, sectors_of(syms))
        print(json.dumps(FW.score(ts), indent=1, default=str))
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
