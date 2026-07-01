#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vwap_study.py
-------------
ГИПОТЕЗА #1: чистый возврат к VWAP — НЕ направленная идея.
Перерастяжение от внутридневной справедливой цены тянет назад,
независимо от того, бычий рынок или медвежий. Лучший (и последний из
списка) шанс на режим-независимый край.

Пред-регистрация (НЕ тюнить под результат):
  - VWAP суточный, якорь 00:00 UTC, типичная цена (H+L+C)/3 * объём;
  - событие = первый бар, где |close-VWAP| пересекает 2*ATR снизу вверх;
  - сделка к VWAP в обе стороны (выше VWAP -> шорт, ниже -> лонг);
  - R = 1.5*ATR; барьер +1R (к VWAP) / -1R (от VWAP), пессимистично;
  - горизонт 48 баров.

Четыре вопроса:
  1) есть ли край возврата (win>0.5, E[R]net>0 после издержек);
  2) растёт ли он с растяжением (монотонность по |stretch| = "почему");
  3) симметричен ли (выше/ниже VWAP одинаково — иначе направленная ставка);
  4) держится ли на OOS.

Запуск (кэш свечей берётся из trend_cache):
  python vwap_study.py --symbol BTCUSDT --interval 60 --split 2026-01-02
  (нет кэша -> добавь --download)
"""

import argparse
import os
import sys
import time
import numpy as np
import pandas as pd

BASE = "https://api.bybit.com"
TAKER_ROUND = 0.0011


def _get(session, path, params, max_retry=5):
    import requests
    for a in range(max_retry):
        r = session.get(BASE + path, params=params, timeout=20)
        if r.status_code == 200 and r.json().get("retCode") == 0:
            return r.json()["result"]
        time.sleep(1.0 + a)
    raise RuntimeError(f"Bybit error {path}: {r.text[:200]}")


def download_kline(symbol, interval, category="linear"):
    import requests
    s = requests.Session(); rows, end = [], None
    while True:
        p = {"category": category, "symbol": symbol, "interval": interval, "limit": 1000}
        if end is not None:
            p["end"] = end
        lst = _get(s, "/v5/market/kline", p).get("list", [])
        if not lst:
            break
        rows.extend(lst)
        new_end = sorted(int(x[0]) for x in lst)[0] - 1
        if end is not None and new_end >= end:
            break
        end = new_end
        if len(lst) < 1000:
            break
        time.sleep(0.2)
    df = pd.DataFrame(rows, columns=["start", "o", "h", "l", "c", "v", "to"]).drop_duplicates("start")
    df["ts"] = pd.to_datetime(df["start"].astype("int64"), unit="ms", utc=True)
    for col in ["o", "h", "l", "c", "v"]:
        df[col] = df[col].astype(float)
    return df[["ts", "o", "h", "l", "c", "v"]].sort_values("ts").reset_index(drop=True)


def atr(df, period=14):
    h, l, c = df["h"].values, df["l"].values, df["c"].values
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).ewm(span=period, adjust=False).mean().values


def build_events(px, cfg):
    px = px.sort_values("ts").reset_index(drop=True)
    px["date"] = px["ts"].dt.tz_convert("UTC").dt.date
    tp = (px["h"] + px["l"] + px["c"]) / 3.0
    pv = tp * px["v"]
    # суточный якорь VWAP без заглядывания вперёд (кумулятив внутри дня)
    px["cum_pv"] = pv.groupby(px["date"]).cumsum()
    px["cum_v"] = px["v"].groupby(px["date"]).cumsum()
    px["vwap"] = px["cum_pv"] / px["cum_v"].replace(0, np.nan)
    px["atr"] = atr(px, cfg["atr_period"])
    px["stretch"] = (px["c"] - px["vwap"]) / px["atr"]

    o, h, l, c = px["o"].values, px["h"].values, px["l"].values, px["c"].values
    atrv, st, ts = px["atr"].values, px["stretch"].values, px["ts"].values
    n = len(px); H = cfg["horizon"]; k = cfg["trigger_atr"]; sk = cfg["stop_atr"]

    rows = []
    for i in range(cfg["atr_period"] + 2, n - 1):
        if atrv[i] <= 0 or not np.isfinite(st[i]) or not np.isfinite(st[i - 1]):
            continue
        # первый бар, пересекающий растяжение 2*ATR
        if abs(st[i]) < k or abs(st[i - 1]) >= k:
            continue
        d = -1 if st[i] > 0 else 1          # к VWAP: выше -> шорт, ниже -> лонг
        side = "above" if st[i] > 0 else "below"
        entry = c[i]; oneR = sk * atrv[i]
        if oneR <= 0:
            continue
        outcome, mfe, mae = "TIMEOUT", 0.0, 0.0
        for j in range(i + 1, min(i + 1 + H, n)):
            if d == 1:
                favR = (h[j] - entry) / oneR; advR = (entry - l[j]) / oneR
            else:
                favR = (entry - l[j]) / oneR; advR = (h[j] - entry) / oneR
            mfe = max(mfe, favR); mae = max(mae, advR)
            if advR >= 1:
                outcome = "LOSS"; break
            if favR >= 1:
                outcome = "WIN"; break
        rows.append(dict(
            ts=pd.Timestamp(ts[i]), side=side, stretch=abs(st[i]),
            hour=pd.Timestamp(ts[i]).hour, entry=entry, oneR=oneR,
            outcome=outcome, win=(1 if outcome == "WIN" else (0 if outcome == "LOSS" else -1)),
            mfeR=mfe, maeR=mae,
        ))
    ev = pd.DataFrame(rows)
    ev["day"] = ev["ts"].dt.date
    ev["costR"] = (ev["entry"] * TAKER_ROUND) / ev["oneR"]
    return ev


def expectancy_R(p, cost=0.0):
    return (2 * p - 1) - cost


def block(ev, tag):
    b = ev[ev["outcome"].isin(["WIN", "LOSS"])].copy()
    b["win"] = (b["outcome"] == "WIN").astype(int)
    n = len(b)
    print("=" * 66)
    print(f"БЛОК: {tag}   (разрешённых: {n})")
    print("=" * 66)
    if n == 0:
        print("  пусто"); return
    p = b["win"].mean(); cost = b["costR"].mean(); se = np.sqrt(0.25 / n)
    print(f"  возврат: win={p:.3f}  E[R]net={expectancy_R(p, cost):+.3f}  "
          f"costR={cost:.3f}  SE={se:.3f}")
    # симметрия выше/ниже VWAP
    print(f"\n  {'сторона':>8} | {'n':>5} | {'win':>6} | {'E[R]net':>8}")
    for val, g in b.groupby("side", observed=True):
        pp = g["win"].mean(); cc = g["costR"].mean()
        print(f"  {val:>8} | {len(g):>5} | {pp:>6.3f} | {expectancy_R(pp, cc):>+8.3f}")
    # монотонность по растяжению
    try:
        b2 = b.copy(); b2["q"] = pd.qcut(b2["stretch"], 4, duplicates="drop")
        print(f"\n  растяжение (квантили |stretch| в ATR): чем дальше — тем сильнее тянет?")
        for val, g in b2.groupby("q", observed=True):
            pp = g["win"].mean(); cc = g["costR"].mean()
            print(f"    {str(val):>16} | n={len(g):>4} | win={pp:.3f} | E[R]net={expectancy_R(pp, cc):+.3f}")
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--category", default="linear")
    ap.add_argument("--interval", default="60")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--split", default=None)
    ap.add_argument("--cache", default="trend_cache")
    ap.add_argument("--atr-period", type=int, default=14)
    ap.add_argument("--trigger-atr", type=float, default=2.0)
    ap.add_argument("--stop-atr", type=float, default=1.5)
    ap.add_argument("--horizon", type=int, default=48)
    args = ap.parse_args()

    cfg = dict(atr_period=args.atr_period, trigger_atr=args.trigger_atr,
               stop_atr=args.stop_atr, horizon=args.horizon)
    ppath = f"{args.cache}_{args.symbol}_{args.interval}.csv"
    if args.download or not os.path.exists(ppath):
        print("Качаю с Bybit...")
        px = download_kline(args.symbol, args.interval, args.category)
        px.to_csv(ppath, index=False)
    else:
        px = pd.read_csv(ppath, parse_dates=["ts"])

    ev = build_events(px, cfg)
    print(f"\nСобытий перерастяжения: {len(ev)}  "
          f"(above {int((ev['side']=='above').sum())}, below {int((ev['side']=='below').sum())})")
    print("Outcome:", ev["outcome"].value_counts().to_dict())
    block(ev, "ВСЯ ИСТОРИЯ")
    if args.split:
        sd = pd.to_datetime(args.split).date()
        block(ev[ev["day"] < sd], f"IN-SAMPLE (< {args.split})")
        block(ev[ev["day"] >= sd], f"OUT-OF-SAMPLE (>= {args.split})")
        print("\n" + "=" * 66)
        print("ЧТО ИСКАТЬ (4 вопроса)")
        print("=" * 66)
        print("""\
  1) Край: win>0.5 и E[R]net>0 после costR? Если win<=0.5 — возврата нет.
  2) Монотонность: верхние квантили |stretch| должны давать ВЫШЕ win.
     Чем дальше от VWAP, тем сильнее тянет — это структурное "почему".
     Если винрейт плоский по растяжению — это не возврат, а шум.
  3) Симметрия: above и below должны работать ПОХОЖЕ. Если только одна
     сторона — это переодетая направленная ставка, не мин-реверсия.
  4) OOS: всё перечисленное держится после 2026-01-02. Если на OOS
     край/монотонность/симметрия рушатся — VWAP уходит туда же, куда
     остальные пять, и направленно-систематический BTC закрыт.
""")


if __name__ == "__main__":
    sys.exit(main())
