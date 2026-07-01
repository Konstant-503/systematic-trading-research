#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
oi_study.py
-----------
НОВЫЙ ИСТОЧНИК: Open Interest (позиционирование), ортогональный OHLCV.

Связка цена×OI несёт то, чего в свечах нет:
  P up + OI up   -> новые деньги в лонг (конвикшн)
  P up + OI down -> закрытие шортов (слабый рост)
  P dn + OI up   -> новые шорты (конвикшн вниз)
  P dn + OI down -> разгрузка лонгов (слабое падение)

Гипотеза: квадрант предсказывает forward-доходность. Честный тест:
знак позиции по квадранту УЧИМ на IS, ПРИМЕНЯЕМ к OOS без переподбора.

Пред-регистрация: lookback 1 бар; горизонт H баров; издержка 0.0011 за
круг. НЕ тюнить.

Запуск:
  python oi_study.py --symbol BTCUSDT --interval 60 --download --split 2026-01-02
  python oi_study.py --symbol BTCUSDT --interval 15 --download --split 2026-01-02
"""

import argparse
import os
import sys
import time
import numpy as np
import pandas as pd

BASE = "https://api.bybit.com"
TAKER_ROUND = 0.0011
IV_MAP = {"5": "5min", "15": "15min", "30": "30min", "60": "1h", "240": "4h", "D": "1d"}
STEP_MS = {"5min": 300_000, "15min": 900_000, "30min": 1_800_000,
           "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}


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
        ne = sorted(int(x[0]) for x in lst)[0] - 1
        if end is not None and ne >= end:
            break
        end = ne
        if len(lst) < 1000:
            break
        time.sleep(0.2)
    df = pd.DataFrame(rows, columns=["start", "o", "h", "l", "c", "v", "to"]).drop_duplicates("start")
    df["ts"] = pd.to_datetime(df["start"].astype("int64"), unit="ms", utc=True)
    df["close"] = df["c"].astype(float)
    return df[["ts", "close"]].sort_values("ts").reset_index(drop=True)


def download_oi(symbol, interval, category="linear", start_year=2021):
    import requests
    s = requests.Session()
    iv = IV_MAP[interval]; step = STEP_MS[iv]
    cursor = int(pd.Timestamp(f"{start_year}-01-01", tz="UTC").timestamp() * 1000)
    now = int(pd.Timestamp.utcnow().timestamp() * 1000)
    rows = []
    while cursor < now:
        end = cursor + step * 200
        res = _get(s, "/v5/market/open-interest",
                   {"category": category, "symbol": symbol, "intervalTime": iv,
                    "startTime": cursor, "endTime": min(end, now), "limit": 200})
        lst = res.get("list", [])
        if lst:
            rows.extend(lst)
            ts = sorted(int(x["timestamp"]) for x in lst)
            cursor = max(ts[-1] + step, cursor + step * 200)
        else:
            cursor += step * 200
        time.sleep(0.05)
    df = pd.DataFrame(rows).drop_duplicates("timestamp")
    if df.empty:
        raise RuntimeError("OI пуст — проверь символ/интервал")
    df["ts"] = pd.to_datetime(df["timestamp"].astype("int64"), unit="ms", utc=True)
    df["oi"] = df["openInterest"].astype(float)
    return df[["ts", "oi"]].sort_values("ts").reset_index(drop=True)


def build(px, oi, H):
    df = pd.merge_asof(px.sort_values("ts"), oi.sort_values("ts"), on="ts", direction="nearest",
                       tolerance=pd.Timedelta("30min")).dropna(subset=["oi"]).reset_index(drop=True)
    df["pchg"] = df["close"].pct_change()
    df["oichg"] = df["oi"].pct_change()
    df["fwd"] = df["close"].shift(-H) / df["close"] - 1.0
    df = df.dropna(subset=["pchg", "oichg", "fwd"]).reset_index(drop=True)

    def quad(r):
        if r.pchg > 0 and r.oichg > 0:
            return "P+ OI+ (new longs)"
        if r.pchg > 0 and r.oichg <= 0:
            return "P+ OI- (short cover)"
        if r.pchg <= 0 and r.oichg > 0:
            return "P- OI+ (new shorts)"
        return "P- OI- (long unwind)"
    df["quad"] = df.apply(quad, axis=1)
    df["day"] = df["ts"].dt.date
    return df


def quad_table(d, tag):
    print(f"\n  [{tag}]  forward-доходность по квадрантам:")
    print(f"  {'квадрант':>22} | {'n':>5} | {'mean fwd':>9} | {'t':>6} | {'>0':>5}")
    out = {}
    for q, g in d.groupby("quad", observed=True):
        n = len(g); m = g["fwd"].mean(); sd = g["fwd"].std()
        t = m / (sd / np.sqrt(n)) if sd > 0 else 0
        print(f"  {q:>22} | {n:>5} | {m:>+9.4%} | {t:>+6.2f} | {(g['fwd']>0).mean():>5.2f}")
        out[q] = m
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--category", default="linear")
    ap.add_argument("--interval", default="60")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--split", default=None)
    ap.add_argument("--cache", default="oi_cache")
    ap.add_argument("--horizon", type=int, default=24, help="баров вперёд")
    args = ap.parse_args()

    ppath = f"{args.cache}_{args.symbol}_{args.interval}_px.csv"
    opath = f"{args.cache}_{args.symbol}_{args.interval}_oi.csv"
    if args.download or not (os.path.exists(ppath) and os.path.exists(opath)):
        print("Качаю kline + open interest с Bybit...")
        px = download_kline(args.symbol, args.interval, args.category)
        oi = download_oi(args.symbol, args.interval, args.category)
        px.to_csv(ppath, index=False); oi.to_csv(opath, index=False)
        print(f"  px: {len(px)}, oi: {len(oi)}")
    else:
        px = pd.read_csv(ppath, parse_dates=["ts"])
        oi = pd.read_csv(opath, parse_dates=["ts"])

    df = build(px, oi, args.horizon)
    print(f"\nСобытий: {len(df)}  | OI с {df['ts'].min().date()} по {df['ts'].max().date()}")
    quad_table(df, "ВСЯ ИСТОРИЯ")

    if args.split:
        sd = pd.to_datetime(args.split).date()
        is_ = df[df["day"] < sd]; oos = df[df["day"] >= sd]
        is_means = quad_table(is_, f"IS < {args.split}")
        quad_table(oos, f"OOS >= {args.split}")

        pos = {q: (1 if m > 0 else -1) for q, m in is_means.items()}
        cost = TAKER_ROUND
        def strat(d):
            return d.apply(lambda x: pos.get(x["quad"], 0) * x["fwd"], axis=1) - cost
        ris = strat(is_); roos = strat(oos)
        print("\n" + "=" * 60)
        print("СТРАТЕГИЯ: позиции учены на IS, применены к OOS")
        print("=" * 60)
        print(f"  IS : E[ret/trade]={ris.mean():+.4%}  (in-sample, оптимистично)")
        tt = roos.mean() / (roos.std() / np.sqrt(len(roos))) if roos.std() > 0 else 0
        print(f"  OOS: E[ret/trade]={roos.mean():+.4%}  t={tt:+.2f}  n={len(roos)}")
        print("\nЧто значит:")
        print("""\
  - Квадранты должны РАЗДЕЛЯТЬ forward-доходность (одни +, другие -), и
    знак разделения должен совпадать IS vs OOS. Переехали знаки на OOS —
    OI-связь не генерализуется.
  - OOS E[ret/trade] > 0 после издержки = первый НАПРАВЛЕННЫЙ сигнал из
    не-OHLCV источника, переживший OOS. Направленный -> лёг бы и под
    проп, в отличие от carry.
  - Если OOS около нуля/минус — OI на BTC-перпе тоже не даёт устойчивого
    направленного края.
""")


if __name__ == "__main__":
    sys.exit(main())
