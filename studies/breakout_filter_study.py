#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
breakout_filter_study.py
------------------------
Анализ лога из AsiaBreakoutEventLogger.cs (стратегия V1.5 — брейкаут).

Отвечает на два вопроса:
  1) Есть ли у брейкаут-сигнала край ДО издержек, и какие фильтры
     (ATR / объём / close-position / диапазон / направление) реально
     что-то делят (а не подгонка).
  2) Держится ли край вне выборки — через split по дате (--split),
     то есть прямой тест на оверфит V1.5.

Зависимый признак: Win = 1, если цена дошла до +1R раньше -1R
(барьер ≈ фактический TP/SL стратегии). TIMEOUT/OPEN исключаются.

Запуск:
  python breakout_filter_study.py --csv "C:/ATAS/Logs/AsiaBreakout_Events.csv"
  python breakout_filter_study.py --csv "...csv" --split 2025-09-01
"""

import argparse
import sys
import numpy as np
import pandas as pd

DEFAULT_COMMISSION_ROUND = 0.0011  # доля номинала за круг

CAT_FEATURES = ["Dir", "RangeInBand", "AtrInBand"]
NUM_FEATURES = ["VolRatio", "ClosePos", "BreakoutDistPct", "AsiaRange",
                "Atr", "BarsSinceAsiaEnd"]
AUC_FEATURES = ["VolRatio", "ClosePos", "BreakoutDistPct", "AsiaRange",
                "Atr", "Hour", "BarsSinceAsiaEnd"]


def load(csv_path):
    df = pd.read_csv(csv_path)
    for c in ["AsiaRange", "Atr", "VolRatio", "ClosePos", "BreakoutDistPct",
              "Hour", "BarsSinceAsiaEnd", "Entry", "SL", "OneR", "Win",
              "MfeR", "MaeR", "BarsToResolve", "RangeInBand", "AtrInBand"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Day"] = pd.to_datetime(df["Day"], errors="coerce")
    return df


def add_derived(df, comm_rate):
    df["CostR"] = (df["Entry"] * comm_rate) / df["OneR"]
    return df


def binary_subset(df):
    b = df[df["Outcome"].isin(["WIN", "LOSS"])].copy()
    b["Win"] = (b["Outcome"] == "WIN").astype(int)
    return b


def expectancy_R(p, cost_R=0.0):
    return (2.0 * p - 1.0) - cost_R


def baseline(b, tag=""):
    n = len(b)
    if n == 0:
        print(f"  [{tag}] пусто"); return np.nan, np.nan, np.nan
    p = b["Win"].mean()
    cost = b["CostR"].mean()
    se = np.sqrt(0.25 / n)
    print(f"  [{tag}] n={n:>5}  win={p:.3f}  E[R]noCost={expectancy_R(p):+.3f}  "
          f"costR={cost:.3f}  E[R]net={expectancy_R(p, cost):+.3f}  SE={se:.3f}")
    return p, cost, se


def report_categorical(b, col, base_p):
    print(f"\nФИЛЬТР: {col}")
    print(f"  {'bucket':>12} | {'n':>5} | {'share':>6} | {'win':>6} | "
          f"{'E[R]net':>8} | {'lift':>6}")
    total = len(b)
    for val, g in b.groupby(col, observed=True):
        n = len(g); p = g["Win"].mean(); cost = g["CostR"].mean()
        print(f"  {str(val):>12} | {n:>5} | {n/total:>6.2%} | {p:>6.3f} | "
              f"{expectancy_R(p, cost):>+8.3f} | {p-base_p:>+6.3f}")


def report_quantile(b, col, base_p, q=4):
    try:
        bb = b.copy(); bb["_bin"] = pd.qcut(bb[col], q, duplicates="drop")
    except Exception as e:
        print(f"\n[пропуск {col}: {e}]"); return
    print(f"\nФИЛЬТР (квантили): {col}")
    print(f"  {'bucket':>22} | {'n':>5} | {'win':>6} | {'E[R]net':>8} | {'lift':>6}")
    for val, g in bb.groupby("_bin", observed=True):
        n = len(g); p = g["Win"].mean(); cost = g["CostR"].mean()
        print(f"  {str(val):>22} | {n:>5} | {p:>6.3f} | "
              f"{expectancy_R(p, cost):>+8.3f} | {p-base_p:>+6.3f}")


def auc_manual(scores, labels):
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    if n_pos == 0 or n_neg == 0:
        return np.nan
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def report_auc(b):
    print("\n" + "=" * 64)
    print("ОДНОМЕРНЫЙ ВЕС (AUC vs Win, 0.5 = шум)")
    print("=" * 64)
    y = b["Win"].values
    rows = []
    for f in AUC_FEATURES:
        if f not in b.columns:
            continue
        x = b[f].values.astype(float)
        m = ~np.isnan(x)
        if m.sum() < 30:
            continue
        a = auc_manual(x[m], y[m])
        rows.append((f, a, abs(a - 0.5), m.sum()))
    rows.sort(key=lambda r: r[2], reverse=True)
    print(f"  {'feature':>18} | {'AUC':>6} | {'|AUC-.5|':>8} | {'n':>5}")
    for f, a, s, n in rows:
        print(f"  {f:>18} | {a:>6.3f} | {s:>8.3f} | {n:>5}")


def try_multivariate(b):
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import cross_val_score
    except Exception:
        print("\n[sklearn нет — многомерный блок пропущен]"); return
    cols = [f for f in NUM_FEATURES if f in b.columns]
    X = b[cols].astype(float).fillna(b[cols].median())
    y = b["Win"].values
    Xs = StandardScaler().fit_transform(X)
    clf = LogisticRegression(max_iter=1000)
    auc = cross_val_score(clf, Xs, y, cv=5, scoring="roc_auc")
    clf.fit(Xs, y)
    print("\n" + "=" * 64)
    print("МНОГОМЕРНО (логрег, 5-fold CV)")
    print("=" * 64)
    print(f"  CV ROC-AUC : {auc.mean():.3f} +/- {auc.std():.3f}  "
          f"(~0.50 => совокупного edge нет)")
    for c, w in sorted(zip(cols, clf.coef_[0]), key=lambda z: abs(z[1]), reverse=True):
        print(f"  {c:>18} | {w:>+8.3f}")


def in_out_split(b, split_date):
    """Прямой тест на оверфит: IS vs OOS по дате."""
    sd = pd.to_datetime(split_date)
    is_ = b[b["Day"] < sd]
    oos = b[b["Day"] >= sd]
    print("\n" + "=" * 64)
    print(f"IN-SAMPLE / OUT-OF-SAMPLE  (граница {split_date})")
    print("=" * 64)
    pi, ci, _ = baseline(is_, "IS ")
    po, co, _ = baseline(oos, "OOS")

    if len(is_) and len(oos):
        print("\n  Сохранение края по фильтрам (win-rate IS -> OOS):")
        print(f"  {'feature/bucket':>26} | {'IS win':>7} | {'OOS win':>7} | {'держится?':>9}")
        for col in CAT_FEATURES:
            for val in sorted(b[col].dropna().unique()):
                gi = is_[is_[col] == val]; go = oos[oos[col] == val]
                if len(gi) < 30 or len(go) < 30:
                    continue
                wi, wo = gi["Win"].mean(), go["Win"].mean()
                # "держится" = обе стороны базовой линии в одну сторону и выше 0.5
                hold = "да" if (wi > pi and wo > po) or (wi < pi and wo < po) else "нет"
                print(f"  {col + '=' + str(val):>26} | {wi:>7.3f} | {wo:>7.3f} | {hold:>9}")
        print("\n  Вывод по оверфиту: фильтр заслуживает доверия, только если\n"
              "  знак его lift одинаков на IS и OOS. Смена знака = подгонка.")


def run_block(b, comm):
    print("\nРаспределение Outcome:")
    print(b_outcomes.to_string())
    print("\n" + "=" * 64)
    print("БАЗОВАЯ ЛИНИЯ (все брейкауты, фильтры ВЫКЛ)")
    print("=" * 64)
    base_p, base_cost, se = baseline(b, "ALL")
    if len(b) < 50:
        print("  ВНИМАНИЕ: <50 событий — выводы шаткие.")

    for col in CAT_FEATURES:
        report_categorical(b, col, base_p)
    # час отдельной нарезкой
    bh = b.copy()
    bh["HourBucket"] = pd.cut(bh["Hour"], bins=[-1, 8, 10, 12, 14, 24],
                              labels=["<=8", "8-10", "10-12", "12-14", ">14"])
    report_categorical(bh, "HourBucket", base_p)
    for col in NUM_FEATURES + ["MaeR"]:
        report_quantile(b, col, base_p)

    report_auc(b)
    try_multivariate(b)
    return base_p, se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--comm", type=float, default=DEFAULT_COMMISSION_ROUND)
    ap.add_argument("--split", default=None,
                    help="дата IS/OOS, напр. 2025-09-01 (тест на оверфит)")
    args = ap.parse_args()

    df = load(args.csv)
    df = add_derived(df, args.comm)

    global b_outcomes
    b_outcomes = df["Outcome"].value_counts()

    b = binary_subset(df)
    base_p, se = run_block(b, args.comm)

    if args.split:
        in_out_split(b, args.split)

    print("\n" + "=" * 64)
    print("КАК ЧИТАТЬ")
    print("=" * 64)
    print("""\
  - Сначала смотри baseline: win-rate > 0.50 на барьере = у брейкаута
    есть край ДО издержек. costR здесь должен быть мал (~0.05-0.10),
    потому что стоп = полный диапазон — в этом разница с ложным пробоем.
  - Фильтр полезен, только если делит выборку (одна корзина заметно
    выше базовой, другая ниже) И в обеих хватает сделок. Сравнивай lift
    с SE.
  - Блок IS/OOS — главный по твоему вопросу: если знак lift фильтра
    меняется между IS и OOS, это подгонка, и именно она роняет V1.5 на
    свежем периоде. Доверяй только тем фильтрам, что держат знак.
  - MaeR в выводе — не фильтр (это утечка исхода), оставлен для
    проверки корректности барьера: MaeR>=1 должно давать win=0.
""")


if __name__ == "__main__":
    sys.exit(main())
