"""A/B test of method variants on many stocks and two separate periods (blind walk).

    python -m engine.abtest --variant V1 --tickers NVDA,AAPL,... --days 60 --out reports

Period B (older half) is used to CHOOSE a variant, period A (newer half) to CONFIRM it,
so a change that only fits one month or one stock is exposed.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from .analyzer import Settings
from .walk import walk

# Result 19/11/2026 (10 stocks, 60 days, 3,000 blind predictions): V3 best Brier in both periods
# (0.2513 / 0.2565 vs current 0.2552 / 0.2656) → adopted as the default. None beat a 50% coin (0.25).
VARIANTS = {
    "V0": dict(base_mode="full", fund_scale=1.0, w_patterns=0.0),      # before 19/11
    "V3": dict(base_mode="neutral", fund_scale=0.0, w_patterns=0.0),   # adopted 19/11
    # chart-pattern test (09/12): same base, patterns weight 0 / 0.25 / 0.6.
    # Result (15 stocks × 80 days): Brier 1d B/A P0 .2564/.2538, P1 .2598/.2562, P2 .2666/.2614;
    # 5d P0 .2561/.2502, P1 .2597/.2527, P2 .2665/.2580 → patterns add noise; weight 0 adopted.
    "P0": dict(base_mode="neutral", fund_scale=1.0, w_patterns=0.0),
    "P1": dict(base_mode="neutral", fund_scale=1.0, w_patterns=0.25),
    "P2": dict(base_mode="neutral", fund_scale=1.0, w_patterns=0.6),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--tickers", required=True)
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--out", default="reports")
    ap.add_argument("--horizon", type=int, default=1)
    a = ap.parse_args()
    base = dataclasses.replace(Settings(interval="1d", horizon=a.horizon, use_news=False, use_premarket=False),
                               **VARIANTS[a.variant])
    out = {"variant": a.variant, "horizon": a.horizon, "settings": VARIANTS[a.variant], "rows": []}
    for t in a.tickers.split(","):
        rep = walk(t.strip(), a.days, base, progress=lambda p, d, t=t: print(f"{a.variant} {t} {p * 100:4.0f}% {d}", flush=True))
        for r in rep["rows"]:
            if "error" in r:
                continue
            out["rows"].append({"ticker": rep["ticker"], "date": r["date"], "p": r["p_up"],
                                "ret": r["ret_pct"], "level": r["level"], "auc": r["auc"],
                                "pat": r.get("pat_score", 0.0), "pat_conf": r.get("pat_conf", [])})
    Path(a.out).mkdir(exist_ok=True)
    Path(a.out, f"ab_{a.variant}_h{a.horizon}.json").write_text(json.dumps(out, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
