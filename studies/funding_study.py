#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
funding_study.py
----------------
СМЕНА ПОЛЯ: гипотеза #1 — funding rate как сигнал позиционирования.

Пред-регистрируем ДО теста, от "почему":
  Высокий положительный funding = перегруженные лонги платят за крауд.
  Гипотеза: экстремально высокий funding -> отрицательная forward-доходность
  (контртренд: шорт), экстремально низкий/отрицательный -> положительная.
  Связь должна быть МОНОТОННОЙ по квантилям funding. Если её нет —
  гипотеза мертва, идём ко второй, без полировки.

Контртрендовая к funding позиция дополнительно ПОЛУЧАЕТ funding, пока
держится (carry >= 0). Это входит в матожидание.

Сигнал простой (одна фича — funding), OOS-сплит с самого начала,
издержки и карри учтены. Горизонт пред-регистрируем: 1 funding-интервал.

Данные: публичный Bybit V5 (без ключей).
  funding: GET /v5/market/funding/history
  price  : GET /v5/market/kline (часовые свечи)

Запуск:
  python funding_study.py --symbol BTCUSDT --download
  python funding_study.py --symbol BTCUSDT --split 2026-01-01
(--download тянет и кэширует в CSV; без него читает кэш)
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

BASE = "https://api.bybit.com"
TAKER_ROUND = 0.0011  # 0.11% за круг (Bybit taker x2) — как ты подтвердил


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
    raise RuntimeError(f"Bybit error {path} {params}: {r.text[:200]}")


def download_funding(symbol, category="linear"):
    """Идём назад по истории через endTime (limit max 200)."""
    import requests
    s = requests.Session()
    rows, end = [], None
    while True:
        params = {"category": category, "symbol": symbol, "limit": 200}
        if end is not None:
            params["endTime"] = end
        res = _get(s, "/v5/market/funding/history", params)
        lst = res.get("list", [])
        if not lst:
            break
        rows.extend(lst)
        ts = sorted(int(x["fundingRateTimestamp"]) for x in lst)
        new_end = ts[0] - 1
        if end is not None and new_end >= end:
            break
        end = new_end
        if len(lst) < 200:
            break
        time.sleep(0.2)
    df = pd.DataFrame(rows).drop_duplicates("fundingRateTimestamp")
    df["ts"] = pd.to_datetime(df["fundingRateTimestamp"].astype("int64"), unit="ms", utc=True)
    df["funding"] = df["fundingRate"].astype(float)
    return df[["ts", "funding"]].sort_values("ts").reset_index(drop=True)


def download_kline(symbol, category="linear", interval="60"):
    """Часовые свечи, идём назад через end (limit max 1000)."""
    import requests
    s = requests.Session()
    rows, end = [], None
    while True:
        params = {"category": category, "symbol": symbol,
                  "interval": interval, "limit": 1000}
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
    # формат свечи: [start, open, high, low, close, volume, turnover]
    df = pd.DataFrame(rows, columns=["start", "o", "h", "l", "c", "v", "to"])
    df = df.drop_duplicates("start")
    df["ts"] = pd.to_datetime(df["start"].astype("int64"), unit="ms", utc=True)
    df["close"] = df["c"].astype(float)
    return df[["ts", "close"]].sort_values("ts").reset_index(drop=True)


# ----------------------------- BUILD -----------------------------
def build_events(funding, price, horizon_intervals=1):
    """
    Для каждого момента funding: цена в этот момент и через H интервалов.
    Forward-доходность + сумма funding за период удержания (карри).
    """
    price = price.sort_values("ts").reset_index(drop=True)
    funding = funding.sort_values("ts").reset_index(drop=True)

    # цена на/до момента funding (без заглядывания вперёд)
    f = pd.merge_asof(funding, price, on="ts", direction="backward")
    f = f.rename(columns={"close": "px_entry"}).dropna(subset=["px_entry"])

    # цена через horizon funding-интервалов = funding.ts сдвинут на H строк
    f["ts_exit"] = f["ts"].shift(-horizon_intervals)
    f = f.dropna(subset=["ts_exit"])
    exitpx = pd.merge_asof(
        f[["ts_exit"]].rename(columns={"ts_exit": "ts"}).sort_values("ts"),
        price, on="ts", direction="backward"
    ).rename(columns={"close": "px_exit"})
    f = f.reset_index(drop=True)
    f["px_exit"] = exitpx["px_exit"].values

    f = f.dropna(subset=["px_exit"])
    f["fwd_ret"] = f["px_exit"] / f["px_entry"] - 1.0

    # карри: сумма funding за интервалы удержания (включая текущий)
    carry = f["funding"].copy()
    for k in range(1, horizon_intervals):
        carry = carry + f["funding"].shift(-k)
    f["carry_sum"] = carry
    f["day"] = f["ts"].dt.date
    return f.dropna(subset=["carry_sum"]).reset_index(drop=True)


# ----------------------------- ANALYSIS -----------------------------
def quantile_table(df, q=5):
    d = df.copy()
    d["bin"] = pd.qcut(d["funding"], q, duplicates="drop")
    print(f"\n  {'funding bin':>26} | {'n':>5} | {'mean fwd_ret':>12} | "
          f"{'t-stat':>7} | {'win>0':>6}")
    for val, g in d.groupby("bin", observed=True):
        n = len(g); m = g["fwd_ret"].mean(); sd = g["fwd_ret"].std()
        t = m / (sd / np.sqrt(n)) if sd > 0 else 0
        win = (g["fwd_ret"] > 0).mean()
        print(f"  {str(val):>26} | {n:>5} | {m:>+12.4%} | {t:>+7.2f} | {win:>6.3f}")


def strategy_expectancy(df, top_frac=0.2, cost=TAKER_ROUND, tag=""):
    """
    Контртренд к экстремумам funding:
      шорт, если funding в верхних top_frac; лонг, если в нижних.
    Доходность сделки = pos*fwd_ret + carry(>=0) - cost.
    """
    d = df.copy()
    hi = d["funding"].quantile(1 - top_frac)
    lo = d["funding"].quantile(top_frac)
    short = d[d["funding"] >= hi]
    long_ = d[d["funding"] <= lo]

    def leg(g, pos):
        if len(g) == 0:
            return None
        price_pnl = pos * g["fwd_ret"]
        carry = (-pos) * g["carry_sum"]          # contrarian -> carry >= 0
        net = price_pnl + carry - cost
        return net

    s_net = leg(short, -1)
    l_net = leg(long_, +1)
    allnet = pd.concat([x for x in [s_net, l_net] if x is not None])
    n = len(allnet)
    if n == 0:
        print(f"  [{tag}] нет сделок"); return
    m = allnet.mean(); sd = allnet.std()
    t = m / (sd / np.sqrt(n)) if sd > 0 else 0
    print(f"  [{tag}] сделок={n:>5}  E[ret/trade]={m:>+.4%}  "
          f"t={t:>+5.2f}  доля>0={ (allnet>0).mean():.3f}")
    if s_net is not None:
        print(f"        SHORT(hi funding): n={len(s_net):>4}  "
              f"E={s_net.mean():>+.4%}  carryсредн={short['carry_sum'].abs().mean():+.4%}")
    if l_net is not None:
        print(f"        LONG (lo funding): n={len(l_net):>4}  "
              f"E={l_net.mean():>+.4%}  carryсредн={long_['carry_sum'].abs().mean():+.4%}")


def run(df, tag):
    print("=" * 64)
    print(f"БЛОК: {tag}   (событий: {len(df)})")
    print("=" * 64)
    print("Монотонность связи funding -> forward return (квантили):")
    quantile_table(df, q=5)
    print("\nКонтртренд-стратегия (издержки + карри учтены):")
    strategy_expectancy(df, top_frac=0.2, tag="all")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--category", default="linear")
    ap.add_argument("--horizon", type=int, default=1, help="funding-интервалов удержания")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--split", default=None, help="дата IS/OOS, напр. 2026-01-01")
    ap.add_argument("--cache", default="funding_cache")
    args = ap.parse_args()

    fpath = f"{args.cache}_{args.symbol}_funding.csv"
    ppath = f"{args.cache}_{args.symbol}_price.csv"

    if args.download or not (os.path.exists(fpath) and os.path.exists(ppath)):
        print("Качаю с Bybit (это займёт минуту)...")
        fund = download_funding(args.symbol, args.category)
        price = download_kline(args.symbol, args.category)
        fund.to_csv(fpath, index=False); price.to_csv(ppath, index=False)
        print(f"  funding: {len(fund)} строк, price: {len(price)} строк")
    else:
        fund = pd.read_csv(fpath, parse_dates=["ts"])
        price = pd.read_csv(ppath, parse_dates=["ts"])

    df = build_events(fund, price, horizon_intervals=args.horizon)
    if len(df) < 100:
        print(f"ВНИМАНИЕ: всего {len(df)} событий — выводы шаткие.")

    run(df, "ВСЯ ИСТОРИЯ")

    if args.split:
        sd = pd.to_datetime(args.split).date()
        is_ = df[df["day"] < sd]; oos = df[df["day"] >= sd]
        run(is_, f"IN-SAMPLE  (< {args.split})")
        run(oos, f"OUT-OF-SAMPLE  (>= {args.split})")
        print("\n" + "=" * 64)
        print("ЧТО ИСКАТЬ")
        print("=" * 64)
        print("""\
  - Монотонность: верхние квантили funding должны давать ОТРИЦАТЕЛЬНУЮ
    fwd_ret, нижние — положительную. Беспорядок по квантилям = нет связи.
  - E[ret/trade] контртренда должно быть >0 ПОСЛЕ издержек, и carry
    должен заметно помогать (он почти всегда в твою пользу).
  - Главное: знак и монотонность ДОЛЖНЫ сохраниться на OOS. Если на IS
    связь есть, а на OOS разваливается — гипотеза не генерализуется,
    закрываем и идём к сессионным эффектам. Без полировки.
  - t-stat груб (одиночный, без поправки на множественность). Реальная
    планка доверия — устойчивость на OOS, а не t на всей выборке.
""")


if __name__ == "__main__":
    sys.exit(main())
