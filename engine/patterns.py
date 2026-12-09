"""Classic price-action chart patterns (the "BUY / SELL" pattern sheets).

Detected on the bars known so far only (the caller passes a frame that ends at the analysis
moment), so it is safe for historical / blind reports.

SELL patterns: double top, triple top, head & shoulders, rising wedge, descending triangle,
               bear flag, rounding top, breakdown of a symmetrical triangle / rectangle / channel.
BUY patterns:  double bottom, triple bottom, inverse head & shoulders, falling wedge,
               ascending triangle, bull flag, rounding bottom, breakout of a symmetrical
               triangle / rectangle / channel.

Each pattern is reported as "forming" (התבנית נבנית, the signal is weak) or "confirmed"
(the price closed beyond the neckline / trendline – this is when the pattern sheets say
"buy" or "sell"). Every pattern carries its trigger level, a measured-move target and an
invalidation (stop) level.

Note: these patterns are popular, but evidence that they predict prices on their own is
mixed. Their weight in the probability is decided by blind A/B tests (see engine/abtest.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# Measured on REAL data, blind walk 09/12/2026: 15 large US stocks × 80 trading days, daily bars,
# every pattern judged only with bars known on that day. [hits, cases] for the pattern's own
# direction 1 and 5 trading days later. Overall: patterns were right 47.6% (1d) / 47.9% (5d) –
# no better than a coin – and giving them weight made the probabilities worse (Brier) in both
# periods, so their default weight in the probability is 0. They are shown as information.
PATTERN_STATS = {
    "Double top": (29, 64), "Double bottom": (27, 47), "Triple top": (5, 17), "Triple bottom": (2, 12),
    "Head & shoulders": (14, 39), "Inverse head & shoulders": (37, 58),
    "Rising wedge breakdown": (13, 43), "Falling wedge breakout": (9, 32),
    "Ascending triangle breakout": (2, 11), "Ascending triangle breakdown": (10, 19),
    "Descending triangle breakdown": (13, 16), "Descending triangle breakout": (7, 18),
    "Symmetrical triangle breakout": (24, 44), "Symmetrical triangle breakdown": (13, 19),
    "Bull flag": (3, 8), "Bear flag": (5, 16),
}


# ───────────────────────── pivots (zig-zag) ─────────────────────────
def zigzag(x: pd.DataFrame, k: float = 1.5) -> list[dict]:
    """Swing highs/lows. A pivot is confirmed only once price has reversed from it by k × ATR,
    so the newest, still-running swing is never reported as a pivot."""
    hi, lo = x["High"].to_numpy(), x["Low"].to_numpy()
    atr = x["atr"].bfill().ffill().to_numpy()
    piv, trend = [], 0
    up_i = dn_i = ext = 0
    for i in range(1, len(x)):
        th = k * atr[i]
        if trend == 0:
            if hi[i] > hi[up_i]:
                up_i = i
            if lo[i] < lo[dn_i]:
                dn_i = i
            if up_i < i and hi[up_i] - lo[i] >= th:
                piv.append({"i": up_i, "p": float(hi[up_i]), "t": "H"}); trend, ext = -1, i
            elif dn_i < i and hi[i] - lo[dn_i] >= th:
                piv.append({"i": dn_i, "p": float(lo[dn_i]), "t": "L"}); trend, ext = 1, i
        elif trend == 1:                       # rising: track the highest high
            if hi[i] >= hi[ext]:
                ext = i
            elif hi[ext] - lo[i] >= th:
                piv.append({"i": ext, "p": float(hi[ext]), "t": "H"}); trend, ext = -1, i
        else:                                  # falling: track the lowest low
            if lo[i] <= lo[ext]:
                ext = i
            elif hi[i] - lo[ext] >= th:
                piv.append({"i": ext, "p": float(lo[ext]), "t": "L"}); trend, ext = 1, i
    return piv


def _line(i1, p1, i2, p2):
    s = (p2 - p1) / (i2 - i1) if i2 != i1 else 0.0
    return lambda i: p1 + s * (i - i1)


def _pat(name, name_en, direction, status, level, target, stop, conf, lines, start, kind):
    return {"name": name, "name_en": name_en, "dir": direction, "status": status,
            "level": float(level), "target": float(target) if target is not None else None,
            "stop": float(stop) if stop is not None else None, "conf": float(conf),
            "lines": lines, "start": int(start), "kind": kind}


# ───────────────────────── tops / bottoms / head & shoulders ─────────────────────────
def _reversals(P, c, n, atr, tol, price):
    out = []
    H = [p for p in P if p["t"] == "H"]
    L = [p for p in P if p["t"] == "L"]
    recent = n - 45                     # the pattern must have been active recently

    # double / triple top
    if len(H) >= 2 and len(L) >= 1:
        h2, h1 = H[-1], H[-2]
        mids = [l for l in L if h1["i"] < l["i"] < h2["i"]]
        if mids and h2["i"] > recent and abs(h1["p"] - h2["p"]) <= tol and h2["i"] - h1["i"] >= 5:
            neck = min(m["p"] for m in mids)
            top = max(h1["p"], h2["p"])
            if top - neck >= 2 * atr and c <= top + tol:
                triple = len(H) >= 3 and abs(H[-3]["p"] - top) <= tol and \
                    any(H[-3]["i"] < l["i"] < h1["i"] for l in L)
                name, en = ("טריפל טופ", "Triple top") if triple else ("דאבל טופ", "Double top")
                conf = c < neck - 0.1 * atr
                if triple:
                    neck = min(neck, min(l["p"] for l in L if H[-3]["i"] < l["i"] < h1["i"]))
                out.append(_pat(name, en, -1, "confirmed" if conf else "forming", neck,
                                neck - (top - neck), top + 0.5 * atr, 0.75 if triple else 0.65,
                                [[(h1["i"], top), (n, top)], [(h1["i"], neck), (n, neck)]],
                                (H[-3]["i"] if triple else h1["i"]), "reversal"))
    # double / triple bottom
    if len(L) >= 2 and len(H) >= 1:
        l2, l1 = L[-1], L[-2]
        mids = [h for h in H if l1["i"] < h["i"] < l2["i"]]
        if mids and l2["i"] > recent and abs(l1["p"] - l2["p"]) <= tol and l2["i"] - l1["i"] >= 5:
            neck = max(m["p"] for m in mids)
            bot = min(l1["p"], l2["p"])
            if neck - bot >= 2 * atr and c >= bot - tol:
                triple = len(L) >= 3 and abs(L[-3]["p"] - bot) <= tol and \
                    any(L[-3]["i"] < h["i"] < l1["i"] for h in H)
                name, en = ("טריפל בוטום", "Triple bottom") if triple else ("דאבל בוטום", "Double bottom")
                if triple:
                    neck = max(neck, max(h["p"] for h in H if L[-3]["i"] < h["i"] < l1["i"]))
                conf = c > neck + 0.1 * atr
                out.append(_pat(name, en, +1, "confirmed" if conf else "forming", neck,
                                neck + (neck - bot), bot - 0.5 * atr, 0.75 if triple else 0.65,
                                [[(l1["i"], bot), (n, bot)], [(l1["i"], neck), (n, neck)]],
                                (L[-3]["i"] if triple else l1["i"]), "reversal"))
    # head & shoulders (top)
    if len(H) >= 3 and len(L) >= 2:
        ls, hd, rs = H[-3], H[-2], H[-1]
        t1 = [l for l in L if ls["i"] < l["i"] < hd["i"]]
        t2 = [l for l in L if hd["i"] < l["i"] < rs["i"]]
        if t1 and t2 and rs["i"] > recent and hd["p"] > max(ls["p"], rs["p"]) + 0.5 * tol \
                and abs(ls["p"] - rs["p"]) <= 1.5 * tol:
            a, b = min(t1, key=lambda z: z["p"]), min(t2, key=lambda z: z["p"])
            neck = _line(a["i"], a["p"], b["i"], b["p"])
            height = hd["p"] - neck(hd["i"])
            if height >= 2 * atr and c <= hd["p"]:
                conf = c < neck(n) - 0.1 * atr
                out.append(_pat("ראש וכתפיים", "Head & shoulders", -1, "confirmed" if conf else "forming",
                                neck(n), neck(n) - height, rs["p"] + 0.3 * atr, 0.75,
                                [[(a["i"], a["p"]), (n, neck(n))]], ls["i"], "reversal"))
    # inverse head & shoulders
    if len(L) >= 3 and len(H) >= 2:
        ls, hd, rs = L[-3], L[-2], L[-1]
        t1 = [h for h in H if ls["i"] < h["i"] < hd["i"]]
        t2 = [h for h in H if hd["i"] < h["i"] < rs["i"]]
        if t1 and t2 and rs["i"] > recent and hd["p"] < min(ls["p"], rs["p"]) - 0.5 * tol \
                and abs(ls["p"] - rs["p"]) <= 1.5 * tol:
            a, b = max(t1, key=lambda z: z["p"]), max(t2, key=lambda z: z["p"])
            neck = _line(a["i"], a["p"], b["i"], b["p"])
            height = neck(hd["i"]) - hd["p"]
            if height >= 2 * atr and c >= hd["p"]:
                conf = c > neck(n) + 0.1 * atr
                out.append(_pat("ראש וכתפיים הפוך", "Inverse head & shoulders", +1,
                                "confirmed" if conf else "forming", neck(n), neck(n) + height,
                                rs["p"] - 0.3 * atr, 0.75, [[(a["i"], a["p"]), (n, neck(n))]], ls["i"], "reversal"))
    return out


# ───────────────────────── triangles, wedges, channels, rectangles ─────────────────────────
def _fit_side(pts, atr):
    """Use the longest run of recent pivots (4→2) that lies on one straight line."""
    for m in (4, 3, 2):
        if len(pts) < m:
            continue
        sel = pts[-m:]
        xs, ys = [p["i"] for p in sel], [p["p"] for p in sel]
        f = np.polyfit(xs, ys, 1)
        if m == 2 or np.max(np.abs(np.polyval(f, xs) - ys)) <= 0.6 * atr:
            return sel, f
    return None, None


def _trendline_patterns(P, c, n, atr, x):
    Hs, hi_fit = _fit_side([p for p in P if p["t"] == "H"], atr)
    Ls, lo_fit = _fit_side([p for p in P if p["t"] == "L"], atr)
    if Hs is None or Ls is None or len(Hs) + len(Ls) < 5:
        return []          # a real triangle / wedge / channel needs ≥5 touches of its two lines
    start = min(Hs[0]["i"], Ls[0]["i"])
    if n - start < 15 or max(Hs[-1]["i"], Ls[-1]["i"]) < n - 30:
        return []
    span = n - start
    dH, dL = hi_fit[0] * span / atr, lo_fit[0] * span / atr     # change over the pattern, in ATRs
    up = lambda i: np.polyval(hi_fit, i)
    dn = lambda i: np.polyval(lo_fit, i)
    w0, w1 = up(start) - dn(start), up(n) - dn(n)
    if w0 <= 0 or w1 <= -0.5 * atr:
        return []
    # the lines must really contain the price (few closes outside before today)
    closes = x["Close"].to_numpy()[start:n]
    idx = np.arange(start, n)
    outside = np.mean((closes > up(idx) + 0.5 * atr) | (closes < dn(idx) - 0.5 * atr))
    if outside > 0.15:
        return []
    converging, diverging = w1 < 0.75 * w0, w1 > 1.25 * w0
    flat = 1.0
    if abs(dH) < flat and abs(dL) < flat:
        name, en, bias = "מלבן (טווח דשדוש)", "Rectangle", 0
    elif abs(dH) < flat and dL >= flat:
        name, en, bias = "משולש עולה", "Ascending triangle", +1
    elif dH <= -flat and abs(dL) < flat:
        name, en, bias = "משולש יורד", "Descending triangle", -1
    elif dH <= -flat and dL >= flat:
        name, en, bias = "משולש סימטרי", "Symmetrical triangle", 0
    elif dH >= flat and dL >= flat:
        if converging:
            name, en, bias = "טריז עולה", "Rising wedge", -1
        elif diverging:
            name, en, bias = "התרחבות עולה", "Broadening (up)", 0
        else:
            name, en, bias = "תעלה עולה", "Rising channel", 0
    elif dH <= -flat and dL <= -flat:
        if converging:
            name, en, bias = "טריז יורד", "Falling wedge", +1
        elif diverging:
            name, en, bias = "התרחבות יורדת", "Broadening (down)", 0
        else:
            name, en, bias = "תעלה יורדת", "Falling channel", 0
    elif dH >= flat and dL <= -flat:
        name, en, bias = "התרחבות (מגפון)", "Broadening (megaphone)", 0
    else:
        return []
    u, d = up(n), dn(n)
    height = w0
    lines = [[(start, up(start)), (n, u)], [(start, dn(start)), (n, d)]]
    if c > u + 0.25 * atr:
        return [_pat(f"{name} – פריצה למעלה", en + " breakout", +1, "confirmed", u, u + height,
                     max(d, u - 1.5 * atr), 0.65, lines, start, "continuation")]
    if c < d - 0.25 * atr:
        return [_pat(f"{name} – שבירה למטה", en + " breakdown", -1, "confirmed", d, d - height,
                     min(u, d + 1.5 * atr), 0.65, lines, start, "continuation")]
    if bias == 0:
        return [_pat(name, en, 0, "forming", u, None, None, 0.4, lines, start, "neutral")]
    lvl = u if bias > 0 else d
    return [_pat(name, en, bias, "forming", lvl, lvl + bias * height, d if bias > 0 else u, 0.5,
                 lines, start, "continuation")]


# ───────────────────────── flags ─────────────────────────
def _flags(x, n, atr):
    c = x["Close"].to_numpy()
    hi, lo = x["High"].to_numpy(), x["Low"].to_numpy()
    out = []
    for cons in range(5, 21):                  # consolidation length (bars before today)
        p_end = n - cons                       # pole ends here
        p_start = max(0, p_end - 12)
        if p_start >= p_end or p_end <= 0:
            continue
        seg_c = c[p_start:p_end + 1]
        move = seg_c[-1] - seg_c.min() if seg_c[-1] > seg_c[0] else seg_c[-1] - seg_c.max()
        if abs(move) < 4 * atr:
            continue
        box_hi, box_lo = hi[p_end:n].max(), lo[p_end:n].min()
        if box_hi - box_lo > 0.5 * abs(move):
            continue
        if move > 0:          # bull flag: pole up, shallow pullback, break above the flag
            if c[p_end] - box_lo > 0.5 * move:
                continue
            conf = c[n] > box_hi + 0.1 * atr
            out.append(_pat("דגל שורי", "Bull flag", +1, "confirmed" if conf else "forming", box_hi,
                            box_hi + move, box_lo - 0.3 * atr, 0.6,
                            [[(p_end, box_hi), (n, box_hi)], [(p_end, box_lo), (n, box_lo)]], p_start, "continuation"))
        else:
            if box_hi - c[p_end] > 0.5 * -move:
                continue
            conf = c[n] < box_lo - 0.1 * atr
            out.append(_pat("דגל דובי", "Bear flag", -1, "confirmed" if conf else "forming", box_lo,
                            box_lo + move, box_hi + 0.3 * atr, 0.6,
                            [[(p_end, box_hi), (n, box_hi)], [(p_end, box_lo), (n, box_lo)]], p_start, "continuation"))
        break
    return out


# ───────────────────────── rounding bottom / top ─────────────────────────
def _rounding(x, n, atr):
    look = min(80, n)
    if look < 30:
        return []
    y = x["Close"].to_numpy()[n - look + 1:n + 1]
    t = np.arange(len(y))
    a, b, c0 = np.polyfit(t, y, 2)
    fit = np.polyval([a, b, c0], t)
    ss = ((y - y.mean()) ** 2).sum()
    r2 = 1 - ((y - fit) ** 2).sum() / ss if ss else 0
    vx = -b / (2 * a) if a else -1
    depth = abs(np.polyval([a, b, c0], vx) - y[0]) if 0 <= vx < len(y) else 0
    if r2 < 0.75 or not (len(y) * 0.3 <= vx <= len(y) * 0.7) or depth < 3 * atr:
        return []
    rim = y[0]
    if a > 0:
        conf = y[-1] > rim
        return [_pat("תחתית מעוגלת", "Rounding bottom", +1, "confirmed" if conf else "forming", rim,
                     rim + depth, y.min() - 0.3 * atr, 0.55, [], n - look + 1, "reversal")]
    conf = y[-1] < rim
    return [_pat("פסגה מעוגלת", "Rounding top", -1, "confirmed" if conf else "forming", rim,
                 rim - depth, y.max() + 0.3 * atr, 0.55, [], n - look + 1, "reversal")]


# ───────────────────────── public API ─────────────────────────
def detect(x: pd.DataFrame, window: int = 160, k: float = 1.5) -> dict:
    """Detect patterns on the last `window` bars. Returns patterns, score in [-1,1], notes."""
    if len(x) < 40 or "atr" not in x:
        return {"patterns": [], "score": 0.0, "notes": [], "pivots": []}
    w = x.tail(window)
    off = len(x) - len(w)
    n = len(w) - 1
    atr = float(w["atr"].iloc[-1]) or float((w["High"] - w["Low"]).mean())
    c = float(w["Close"].iloc[-1])
    tol = max(0.75 * atr, 0.012 * c)
    P = zigzag(w, k)
    pats = []
    for fn, args in ((_reversals, (P, c, n, atr, tol, c)), (_trendline_patterns, (P, c, n, atr, w)),
                     (_flags, (w, n, atr)), (_rounding, (w, n, atr))):
        try:
            pats += fn(*args)
        except Exception:
            continue
    vol_ok = float(w["vol_ratio"].iloc[-1]) if "vol_ratio" in w and pd.notna(w["vol_ratio"].iloc[-1]) else 1.0
    score, notes = 0.0, []
    idx = w.index
    for p in pats:
        wgt = (1.0 if p["status"] == "confirmed" else 0.4) * p["conf"]
        if p["status"] == "confirmed" and vol_ok >= 1.3:
            wgt *= 1.2
            p["volume_confirmed"] = True
        p["weight"] = wgt
        score += p["dir"] * wgt
        # convert bar indexes to timestamps for drawing
        p["lines_t"] = [[(idx[min(i, n)], float(v)) for i, v in seg] for seg in p["lines"]]
        p["start_t"] = idx[p["start"]]
        p["start"] += off
        icon = "🟢" if p["dir"] > 0 else "🔴" if p["dir"] < 0 else "⚪"
        st = "פריצה מאושרת" if p["status"] == "confirmed" else "בהיווצרות"
        tgt = f" · יעד {p['target']:.2f}" if p["target"] else ""
        sl = f" · ביטול מעל/מתחת {p['stop']:.2f}" if p["stop"] else ""
        vol = " · עם נפח" if p.get("volume_confirmed") else ""
        hist = ""
        if p["status"] == "confirmed" and p["name_en"] in PATTERN_STATS:
            k_, n_ = PATTERN_STATS[p["name_en"]]
            p["measured"] = (k_, n_)
            hist = f" · בבדיקה על נתונים אמיתיים צדקה {k_}/{n_} ({k_ / n_ * 100:.0f}%) תוך 5 ימים"
        notes.append(f"{icon} {p['name']} ({st}) · רמת מפתח {p['level']:.2f}{tgt}{sl}{vol}{hist}")
    return {"patterns": pats, "score": float(np.tanh(score)), "notes": notes,
            "pivots": [{"t": idx[p["i"]], "p": float(p["p"]), "type": p["t"]} for p in P]}
