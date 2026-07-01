#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
trend_pullback_v2.py
--------------------
ИСПРАВЛЕННЫЙ тест #3 (трендследование). Предыдущая версия мерила
симметричный барьер +1R/-1R — неверный измеритель для тренда: тренд
живёт не винрейтом 1:1, а АСИММЕТРИЕЙ (редкие большие 2-5R при низком
винрейте). Здесь:
  - стоп ШИРОКИЙ, ATR-based (oneR = stop_atr * ATR) -> costR падает;
  - исход АСИММЕТРИЧНЫЙ: трекаем полный путь без обрезки на +1R,
    меряем P(дошёл до +2R / +3R раньше -1R) и средний mfeR;
  - сравниваем aligned vs counter; OOS-сплит.

Пред-регистрация (НЕ тюнить под результат): D1 EMA50/100; EMA рабочего
ТФ 50; стоп = 1.5*ATR(14); горизонт 96 баров; цели 2R и 3R; барьер
пессимистичный (при касании стопа и цели в одной свече — стоп первым,
цель засчитывается только строго раньше стопа).

Это ПОСЛЕДНЯЯ форма #3. Не пройдёт — закрываем, идём к VWAP.

Запуск (использует кэш свечей из trend_pullback_study, если он есть):
  python trend_pullback_v2.py --symbol BTCUSDT --interval 60 --split 2026-01-02
  (если кэша нет — добавь --download)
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


def daily_trend(symbol, category, ef=50, es=100):
    d = download_kline(symbol, "D", category)
    d["ef"] = d["c"].ewm(span=ef, adjust=False).mean()
    d["es"] = d["c"].ewm(span=es, adjust=False).mean()
    up = (d["c"] > d["ef"]) & (d["ef"] > d["es"]); dn = (d["c"] < d["ef"]) & (d["ef"] < d["es"])
    d["trend"] = np.where(up, 1, np.where(dn, -1, 0))
    d["trend_use"] = d["trend"].shift(1)
    return d[["ts", "trend_use"]].dropna().reset_index(drop=True)


def atr(df, period=14):
    h, l, c = df["h"].values, df["l"].values, df["c"].values
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).ewm(span=period, adjust=False).mean().values


def build_events(px, trend, cfg):
    px = px.sort_values("ts").reset_index(drop=True)
    px["ema"] = px["c"].ewm(span=cfg["wtf_ema"], adjust=False).mean()
    px["atr"] = atr(px, cfg["atr_period"])
    px = pd.merge_asof(px, trend.rename(columns={"ts": "dts"}),
                       left_on="ts", right_on="dts", direction="backward").dropna(subset=["trend_use"]).reset_index(drop=True)

    o, h, l, c = px["o"].values, px["h"].values, px["l"].values, px["c"].values
    ema, a, tr, ts = px["ema"].values, px["atr"].values, px["trend_use"].values, px["ts"].values
    n = len(px); H = cfg["horizon"]; k = cfg["stop_atr"]

    long_su = (l <= ema) & (c > ema) & (c > o)
    short_su = (h >= ema) & (c < ema) & (c < o)

    rows = []
    for i in range(cfg["wtf_ema"] + 5, n - 1):
        if long_su[i]:
            d = 1
        elif short_su[i]:
            d = -1
        else:
            continue
        if a[i] <= 0:
            continue
        entry = c[i]; oneR = k * a[i]
        aligned = (d == 1 and tr[i] == 1) or (d == -1 and tr[i] == -1)
        counter = (d == 1 and tr[i] == -1) or (d == -1 and tr[i] == 1)
        regime = "neutral" if tr[i] == 0 else ("aligned" if aligned else "counter")

        # полный путь без обрезки
        mfe = mae = 0.0
        stop_bar = t2 = t3 = None
        for jj, j in enumerate(range(i + 1, min(i + 1 + H, n)), start=1):
            if d == 1:
                favR = (h[j] - entry) / oneR; advR = (entry - l[j]) / oneR
            else:
                favR = (entry - l[j]) / oneR; advR = (h[j] - entry) / oneR
            mfe = max(mfe, favR); mae = max(mae, advR)
            if stop_bar is None and advR >= 1:
                stop_bar = jj
            if t2 is None and favR >= 2:
                t2 = jj
            if t3 is None and favR >= 3:
                t3 = jj
        # цель засчитывается, только если строго раньше стопа
        def before_stop(tb):
            return tb is not None and (stop_bar is None or tb < stop_bar)
        rows.append(dict(
            ts=pd.Timestamp(ts[i]), regime=regime,
            mfeR=mfe, maeR=mae,
            hit2=int(before_stop(t2)), hit3=int(before_stop(t3)),
            stopped=int(stop_bar is not None),
            entry=entry, oneR=oneR,
        ))
    ev = pd.DataFrame(rows)
    ev["day"] = ev["ts"].dt.date
    ev["costR"] = (ev["entry"] * TAKER_ROUND) / ev["oneR"]
    return ev


def block(ev, tag):
    print("=" * 70)
    print(f"БЛОК: {tag}   (событий: {len(ev)})")
    print("=" * 70)
    if len(ev) == 0:
        print("  пусто"); return
    cost = ev["costR"].mean()
    print(f"  costR средн.: {cost:.3f}   (стоп широкий -> должно быть мало)")
    print(f"\n  {'регим':>9} | {'n':>5} | {'P(+2R)':>7} | {'P(+3R)':>7} | "
          f"{'mfeR ср':>8} | {'E[R]@2':>7} | {'E[R]@3':>7}")
    for val, g in ev.groupby("regime", observed=True):
        n = len(g); p2 = g["hit2"].mean(); p3 = g["hit3"].mean()
        cc = g["costR"].mean(); mf = g["mfeR"].mean()
        e2 = p2 * 2 - (1 - p2) * 1 - cc      # risk1 -> target2 (loser=-1R)
        e3 = p3 * 3 - (1 - p3) * 1 - cc
        print(f"  {val:>9} | {n:>5} | {p2:>7.3f} | {p3:>7.3f} | "
              f"{mf:>8.3f} | {e2:>+7.3f} | {e3:>+7.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--category", default="linear")
    ap.add_argument("--interval", default="60")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--split", default=None)
    ap.add_argument("--cache", default="trend_cache")
    ap.add_argument("--wtf-ema", type=int, default=50)
    ap.add_argument("--atr-period", type=int, default=14)
    ap.add_argument("--stop-atr", type=float, default=1.5)
    ap.add_argument("--horizon", type=int, default=96)
    args = ap.parse_args()

    cfg = dict(wtf_ema=args.wtf_ema, atr_period=args.atr_period,
               stop_atr=args.stop_atr, horizon=args.horizon)
    ppath = f"{args.cache}_{args.symbol}_{args.interval}.csv"
    dpath = f"{args.cache}_{args.symbol}_D1trend.csv"
    if args.download or not (os.path.exists(ppath) and os.path.exists(dpath)):
        print("Качаю с Bybit...")
        px = download_kline(args.symbol, args.interval, args.category)
        tr = daily_trend(args.symbol, args.category)
        px.to_csv(ppath, index=False); tr.to_csv(dpath, index=False)
    else:
        px = pd.read_csv(ppath, parse_dates=["ts"])
        tr = pd.read_csv(dpath, parse_dates=["ts"])

    ev = build_events(px, tr, cfg)
    print(f"\nСобытий: {len(ev)}  (aligned {int((ev['regime']=='aligned').sum())}, "
          f"counter {int((ev['regime']=='counter').sum())}, neutral {int((ev['regime']=='neutral').sum())})")
    block(ev, "ВСЯ ИСТОРИЯ")
    if args.split:
        sd = pd.to_datetime(args.split).date()
        block(ev[ev["day"] < sd], f"IN-SAMPLE (< {args.split})")
        block(ev[ev["day"] >= sd], f"OUT-OF-SAMPLE (>= {args.split})")
        print("\n" + "=" * 70)
        print("ЧТО ИСКАТЬ (правильный тест тренда)")
        print("=" * 70)
        print("""\
  - У ALIGNED правый хвост должен быть ЖИРНЕЕ counter: выше P(+2R) и
    P(+3R), выше средний mfeR. Это и есть механизм тренда.
  - E[R]@2 / E[R]@3 у aligned должно быть ПОЛОЖИТЕЛЬНЫМ после costR,
    у counter — нет.
  - И это должно держаться на OOS: знак не переворачивается, aligned
    остаётся жирнее counter. Если на OOS aligned схлопывается или
    counter догоняет — тренд тут мёртв, идём к VWAP. Реанимаций больше нет.
  - costR теперь должен быть мал (~0.08-0.12); если всё ещё высокий —
    подними --stop-atr.
""")


if __name__ == "__main__":
    sys.exit(main())
