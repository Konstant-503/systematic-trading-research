#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
trend_pullback_study.py
-----------------------
ГИПОТЕЗА #3: трендовое продолжение. Откат к EMA рабочего ТФ В НАПРАВЛЕНИИ
дневного тренда имеет край; откат против тренда — нет; и это переживает
2026-OOS, который перевернул фиксированный лонг брейкаута.

Дисциплина (как договорились):
  - ловим откаты в ОБЕ стороны, метим aligned/counter — не зашиваем
    направление руками, даём данным показать, что alignment важен;
  - D1-тренд считается БЕЗ заглядывания вперёд (берём тренд по
    последнему ЗАВЕРШЁННОМУ дню, сдвиг на 1);
  - сигнал простой, пред-регистрированный (D1 EMA50/100; EMA рабочего
    ТФ; откат = свеча задела EMA и закрылась обратно по импульсу);
  - исход — симметричный барьер +1R/-1R; издержки и OOS-сплит на месте.
  НЕ подбирай EMA/буфер/горизонт под результат.

Запуск:
  python trend_pullback_study.py --symbol BTCUSDT --interval 60 --download
  python trend_pullback_study.py --symbol BTCUSDT --interval 60 --split 2026-01-02
  python trend_pullback_study.py --symbol BTCUSDT --interval 15 --download
"""

import argparse
import os
import sys
import time
import numpy as np
import pandas as pd

BASE = "https://api.bybit.com"
TAKER_ROUND = 0.0011


# ----------------------------- DOWNLOAD -----------------------------
def _get(session, path, params, max_retry=5):
    import requests
    for attempt in range(max_retry):
        r = session.get(BASE + path, params=params, timeout=20)
        if r.status_code == 200:
            j = r.json()
            if j.get("retCode") == 0:
                return j["result"]
        time.sleep(1.0 + attempt)
    raise RuntimeError(f"Bybit error {path}: {r.text[:200]}")


def download_kline(symbol, interval, category="linear"):
    import requests
    s = requests.Session()
    rows, end = [], None
    while True:
        params = {"category": category, "symbol": symbol, "interval": interval, "limit": 1000}
        if end is not None:
            params["end"] = end
        res = _get(s, "/v5/market/kline", params)
        lst = res.get("list", [])
        if not lst:
            break
        rows.extend(lst)
        ts = sorted(int(x[0]) for x in lst)
        new_end = ts[0] - 1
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


# ----------------------------- D1 TREND (no lookahead) -----------------------------
def daily_trend(symbol, category, ema_fast=50, ema_slow=100):
    d = download_kline(symbol, "D", category)
    d["ema_f"] = d["c"].ewm(span=ema_fast, adjust=False).mean()
    d["ema_s"] = d["c"].ewm(span=ema_slow, adjust=False).mean()
    up = (d["c"] > d["ema_f"]) & (d["ema_f"] > d["ema_s"])
    dn = (d["c"] < d["ema_f"]) & (d["ema_f"] < d["ema_s"])
    d["trend"] = np.where(up, 1, np.where(dn, -1, 0))
    d["gap"] = (d["ema_f"] - d["ema_s"]) / d["c"]   # сила/знак тренда
    # сдвиг на 1 завершённый день -> никакого заглядывания вперёд
    d["trend_use"] = d["trend"].shift(1)
    d["gap_use"] = d["gap"].shift(1)
    return d[["ts", "trend_use", "gap_use"]].dropna().reset_index(drop=True)


# ----------------------------- BUILD EVENTS -----------------------------
def atr(df, period=14):
    h, l, c = df["h"].values, df["l"].values, df["c"].values
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).ewm(span=period, adjust=False).mean().values


def build_events(px, trend, cfg):
    px = px.sort_values("ts").reset_index(drop=True)
    px["ema"] = px["c"].ewm(span=cfg["wtf_ema"], adjust=False).mean()
    px["atr"] = atr(px, cfg["atr_period"])
    px["ema_slope"] = px["ema"].diff(cfg["slope_lookback"]) / px["ema"]

    # D1-тренд на каждый бар (backward asof = последний завершённый день)
    px = pd.merge_asof(px, trend.rename(columns={"ts": "dts"}),
                       left_on="ts", right_on="dts", direction="backward")
    px = px.dropna(subset=["trend_use"]).reset_index(drop=True)

    o, h, l, c = px["o"].values, px["h"].values, px["l"].values, px["c"].values
    ema, a, slope = px["ema"].values, px["atr"].values, px["ema_slope"].values
    tr = px["trend_use"].values
    gap = px["gap_use"].values
    ts = px["ts"].values
    n = len(px)

    # откат+реклейм в обе стороны
    long_setup = (l <= ema) & (c > ema) & (c > o)
    short_setup = (h >= ema) & (c < ema) & (c < o)

    H = cfg["horizon"]
    buf = cfg["buffer_atr"]
    rows = []
    for i in range(cfg["wtf_ema"] + 5, n - 1):
        if long_setup[i]:
            d = 1; entry = c[i]; stop = l[i] - buf * a[i]
        elif short_setup[i]:
            d = -1; entry = c[i]; stop = h[i] + buf * a[i]
        else:
            continue
        oneR = abs(entry - stop)
        if oneR <= 0 or a[i] <= 0:
            continue

        aligned = int((d == 1 and tr[i] == 1) or (d == -1 and tr[i] == -1))
        counter = int((d == 1 and tr[i] == -1) or (d == -1 and tr[i] == 1))
        if tr[i] == 0:
            regime = "neutral"
        else:
            regime = "aligned" if aligned else "counter"

        # барьер +1R/-1R, пессимистично
        outcome, mfe, maxadv, btr = "TIMEOUT", 0.0, 0.0, H
        for j in range(i + 1, min(i + 1 + H, n)):
            if d == 1:
                favR = (h[j] - entry) / oneR; advR = (entry - l[j]) / oneR
            else:
                favR = (entry - l[j]) / oneR; advR = (h[j] - entry) / oneR
            mfe = max(mfe, favR); maxadv = max(maxadv, advR)
            if advR >= 1:
                outcome, btr = "LOSS", j - i; break
            if favR >= 1:
                outcome, btr = "WIN", j - i; break

        rows.append(dict(
            ts=pd.Timestamp(ts[i]), dir=("LONG" if d == 1 else "SHORT"),
            regime=regime, aligned=aligned, counter=counter,
            trend=int(tr[i]), d1gap=gap[i],
            pullback_depth=abs(entry - ema[i]) / a[i] if a[i] > 0 else 0,
            atr=a[i], ema_slope=slope[i], hour=pd.Timestamp(ts[i]).hour,
            entry=entry, stop=stop, oneR=oneR,
            outcome=outcome, win=(1 if outcome == "WIN" else (0 if outcome == "LOSS" else -1)),
            mfeR=mfe, maeR=maxadv, bars=btr,
        ))
    ev = pd.DataFrame(rows)
    ev["day"] = ev["ts"].dt.date
    ev["costR"] = (ev["entry"] * TAKER_ROUND) / ev["oneR"]
    return ev


# ----------------------------- ANALYSIS -----------------------------
def expectancy_R(p, cost=0.0):
    return (2 * p - 1) - cost


def block(ev, tag):
    b = ev[ev["outcome"].isin(["WIN", "LOSS"])].copy()
    b["win"] = (b["outcome"] == "WIN").astype(int)
    n = len(b)
    print("=" * 64)
    print(f"БЛОК: {tag}   (разрешённых событий: {n})")
    print("=" * 64)
    if n == 0:
        print("  пусто"); return
    p = b["win"].mean(); cost = b["costR"].mean(); se = np.sqrt(0.25 / n)
    print(f"  база: win={p:.3f}  E[R]net={expectancy_R(p, cost):+.3f}  "
          f"costR={cost:.3f}  SE={se:.3f}")
    print(f"\n  {'регим':>10} | {'n':>5} | {'win':>6} | {'E[R]net':>8} | {'lift':>6}")
    for val, g in b.groupby("regime", observed=True):
        pp = g["win"].mean(); cc = g["costR"].mean()
        print(f"  {val:>10} | {len(g):>5} | {pp:>6.3f} | {expectancy_R(pp, cc):>+8.3f} | {pp-p:>+6.3f}")
    # глубина отката квантилями (на aligned)
    al = b[b["regime"] == "aligned"]
    if len(al) > 80:
        al = al.copy(); al["q"] = pd.qcut(al["pullback_depth"], 4, duplicates="drop")
        print(f"\n  откат глубже (только aligned), по квантилям ATR-глубины:")
        for val, g in al.groupby("q", observed=True):
            print(f"    {str(val):>20} | n={len(g):>4} | win={g['win'].mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--category", default="linear")
    ap.add_argument("--interval", default="60", help="60=H1, 15=M15")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--split", default=None)
    ap.add_argument("--cache", default="trend_cache")
    # пред-регистрированные дефолты — не тюнить под результат
    ap.add_argument("--wtf-ema", type=int, default=50)
    ap.add_argument("--atr-period", type=int, default=14)
    ap.add_argument("--buffer-atr", type=float, default=0.1)
    ap.add_argument("--slope-lookback", type=int, default=10)
    ap.add_argument("--horizon", type=int, default=48, help="баров на разрешение барьера")
    args = ap.parse_args()

    cfg = dict(wtf_ema=args.wtf_ema, atr_period=args.atr_period,
               buffer_atr=args.buffer_atr, slope_lookback=args.slope_lookback,
               horizon=args.horizon)

    ppath = f"{args.cache}_{args.symbol}_{args.interval}.csv"
    dpath = f"{args.cache}_{args.symbol}_D1trend.csv"
    if args.download or not (os.path.exists(ppath) and os.path.exists(dpath)):
        print("Качаю с Bybit...")
        px = download_kline(args.symbol, args.interval, args.category)
        tr = daily_trend(args.symbol, args.category)
        px.to_csv(ppath, index=False); tr.to_csv(dpath, index=False)
        print(f"  баров {args.interval}: {len(px)}, дней тренда: {len(tr)}")
    else:
        px = pd.read_csv(ppath, parse_dates=["ts"])
        tr = pd.read_csv(dpath, parse_dates=["ts"])

    ev = build_events(px, tr, cfg)
    print(f"\nВсего событий-откатов: {len(ev)}  "
          f"(aligned {int((ev['regime']=='aligned').sum())}, "
          f"counter {int((ev['regime']=='counter').sum())}, "
          f"neutral {int((ev['regime']=='neutral').sum())})")
    print("Outcome:", ev["outcome"].value_counts().to_dict())

    block(ev, "ВСЯ ИСТОРИЯ")
    if args.split:
        sd = pd.to_datetime(args.split).date()
        block(ev[ev["day"] < sd], f"IN-SAMPLE (< {args.split})")
        block(ev[ev["day"] >= sd], f"OUT-OF-SAMPLE (>= {args.split})")
        print("\n" + "=" * 64)
        print("ЧТО ИСКАТЬ")
        print("=" * 64)
        print("""\
  - ГЛАВНОЕ: на IS aligned (откат по тренду) должен бить counter и базу,
    а counter — быть около/ниже нуля. Это и есть проверка "почему".
  - И это должно ПЕРЕЖИТЬ OOS: aligned остаётся положительным, знак не
    переворачивается. Если на OOS aligned схлопывается или counter
    обгоняет — трендследование тут такое же режимное, как брейкаут,
    закрываем и идём к чистому VWAP-возврату.
  - Смотри costR: если стоп по откату слишком тугой, издержка съест
    край, как в ложном пробое. Тогда нужен более широкий стоп (ATR).
  - lift сравнивай с SE. И помни про рваную просадку тренда — даже
    живой край здесь под жёсткие лимиты пропа ложится плохо.
""")


if __name__ == "__main__":
    sys.exit(main())
