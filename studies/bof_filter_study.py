#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bof_filter_study.py
-------------------
Анализ лога событий из AsiaBofEventLogger.cs.

Цель: померить, какие фильтры РЕАЛЬНО несут предсказательную силу,
по выборке БЕЗ selection bias (фильтры в индикаторе выключены).

Зависимый признак (барьерный): Win = 1 если цена дошла до +1R
раньше -1R, 0 — наоборот. Outcome=WIN/LOSS бинарны;
TIMEOUT/OPEN исключаются из теста edge (их разбираем отдельно).

Метрики по фильтру:
  - доля сделок (count, share)
  - win-rate
  - expectancy в R: при симметричном барьере E[R] = 2*p - 1
  - то же с учётом комиссии (приближённо, в R)
  - lift к базовой линии

Запуск:
  python bof_filter_study.py --csv "C:/ATAS/Logs/AsiaBOF_Events.csv"
"""

import argparse
import sys
import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# Допущения по издержкам. Комиссия задаётся как доля номинала за КРУГ.
# Перевод в R: cost_R = (entry * comm_rate) / oneR_points  (на круг).
# Это та самая поправка, которой не хватало в боевом индикаторе.
# --------------------------------------------------------------------------
DEFAULT_COMMISSION_ROUND = 0.0011  # 0.11% за круг


def load(csv_path):
    df = pd.read_csv(csv_path)
    # числовые колонки
    num = ["AsiaRange", "BreakoutDepthPct", "ClosePos", "WickBeyondLevel",
           "Body", "WickVsBody", "CandleRange", "EmaDist", "Hour",
           "BarsSinceAsiaEnd", "Entry", "SL", "OneR", "Win", "MfeR",
           "MaeR", "BarsToResolve", "RangeInBand", "AboveEma", "PatternType"]
    for c in num:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def add_derived(df, comm_rate):
    # комиссия в R-эквиваленте (на круг)
    df["CostR"] = (df["Entry"] * comm_rate) / df["OneR"]
    # closePos в терминах "качество отвержения": для SHORT хотим низкий
    # closePos, для LONG — высокий. Нормируем в единый "RejectQuality" 0..1,
    # где 1 = идеальное отвержение в нужную сторону.
    df["RejectQuality"] = np.where(df["Dir"] == "LONG",
                                   df["ClosePos"],
                                   1.0 - df["ClosePos"])
    return df


def binary_subset(df):
    """Только разрешённые барьеры (WIN/LOSS)."""
    b = df[df["Outcome"].isin(["WIN", "LOSS"])].copy()
    b["Win"] = (b["Outcome"] == "WIN").astype(int)
    return b


def expectancy_R(p, cost_R=0.0):
    """Симметричный барьер: E[R] = 2p - 1, минус издержки за круг."""
    return (2.0 * p - 1.0) - cost_R


def report_baseline(b):
    n = len(b)
    p = b["Win"].mean()
    cost = b["CostR"].mean()
    print("=" * 64)
    print("БАЗОВАЯ ЛИНИЯ (все события, фильтры ВЫКЛ)")
    print("=" * 64)
    print(f"  событий (WIN/LOSS) : {n}")
    print(f"  win-rate           : {p:.3f}")
    print(f"  E[R] без издержек  : {expectancy_R(p):+.3f}")
    print(f"  средняя комиссия R : {cost:.3f}")
    print(f"  E[R] с издержками  : {expectancy_R(p, cost):+.3f}")
    # грубый ориентир значимости относительно p=0.5
    se = np.sqrt(0.25 / n) if n > 0 else np.nan
    print(f"  SE win-rate (~)    : {se:.3f}  (95% ~ +/-{1.96*se:.3f})")
    print()
    return p, cost


def report_categorical(b, col, base_p, base_cost, label=None):
    label = label or col
    print("-" * 64)
    print(f"ФИЛЬТР: {label}")
    print("-" * 64)
    print(f"  {'bucket':>14} | {'n':>5} | {'share':>6} | {'win':>6} | "
          f"{'E[R]net':>8} | {'lift':>6}")
    total = len(b)
    for val, g in b.groupby(col):
        n = len(g)
        p = g["Win"].mean()
        cost = g["CostR"].mean()
        e = expectancy_R(p, cost)
        lift = p - base_p
        print(f"  {str(val):>14} | {n:>5} | {n/total:>6.2%} | {p:>6.3f} | "
              f"{e:>+8.3f} | {lift:>+6.3f}")
    print()


def report_quantile(b, col, base_p, base_cost, q=4):
    """Числовую фичу режем на квантильные корзины."""
    try:
        b = b.copy()
        b["_bin"] = pd.qcut(b[col], q, duplicates="drop")
    except Exception as e:
        print(f"[пропуск {col}: {e}]\n")
        return
    print("-" * 64)
    print(f"ФИЛЬТР (квантили): {col}")
    print("-" * 64)
    print(f"  {'bucket':>22} | {'n':>5} | {'win':>6} | {'E[R]net':>8} | {'lift':>6}")
    for val, g in b.groupby("_bin", observed=True):
        n = len(g)
        p = g["Win"].mean()
        cost = g["CostR"].mean()
        e = expectancy_R(p, cost)
        print(f"  {str(val):>22} | {n:>5} | {p:>6.3f} | {e:>+8.3f} | {p-base_p:>+6.3f}")
    print()


def auc_manual(scores, labels):
    """AUC через Манна-Уитни, без sklearn. 0.5 = шум."""
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n_pos = pos.sum()
    n_neg = (~pos).sum()
    if n_pos == 0 or n_neg == 0:
        return np.nan
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def report_auc(b, features):
    print("=" * 64)
    print("ОДНОМЕРНЫЙ ВЕС (AUC vs Win, 0.5 = шум)")
    print("=" * 64)
    rows = []
    y = b["Win"].values
    for f in features:
        if f not in b.columns:
            continue
        x = b[f].values.astype(float)
        m = ~np.isnan(x)
        if m.sum() < 30:
            continue
        a = auc_manual(x[m], y[m])
        # симметрично: интересна сила, а не направление
        strength = abs(a - 0.5)
        rows.append((f, a, strength, m.sum()))
    rows.sort(key=lambda r: r[2], reverse=True)
    print(f"  {'feature':>18} | {'AUC':>6} | {'|AUC-.5|':>8} | {'n':>5}")
    for f, a, s, n in rows:
        print(f"  {f:>18} | {a:>6.3f} | {s:>8.3f} | {n:>5}")
    print()


def try_multivariate(b, features):
    """Опционально: важности из логрегрессии (если есть sklearn)."""
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import cross_val_score
    except Exception:
        print("[sklearn не установлен — многомерный блок пропущен]\n")
        return
    cols = [f for f in features if f in b.columns]
    X = b[cols].astype(float).fillna(b[cols].median())
    y = b["Win"].values
    Xs = StandardScaler().fit_transform(X)
    clf = LogisticRegression(max_iter=1000)
    # честная проверка: кросс-валидация, а не in-sample
    auc = cross_val_score(clf, Xs, y, cv=5, scoring="roc_auc")
    clf.fit(Xs, y)
    print("=" * 64)
    print("МНОГОМЕРНО (логрег, 5-fold CV)")
    print("=" * 64)
    print(f"  CV ROC-AUC : {auc.mean():.3f} +/- {auc.std():.3f}")
    print(f"  (близко к 0.50 => совокупного edge во фичах нет)\n")
    coefs = sorted(zip(cols, clf.coef_[0]), key=lambda z: abs(z[1]), reverse=True)
    print(f"  {'feature':>18} | {'coef(std)':>10}")
    for c, w in coefs:
        print(f"  {c:>18} | {w:>+10.3f}")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="путь к AsiaBOF_Events.csv")
    ap.add_argument("--comm", type=float, default=DEFAULT_COMMISSION_ROUND)
    args = ap.parse_args()

    df = load(args.csv)
    df = add_derived(df, args.comm)

    # распределение исходов — сразу видно, сколько барьеров не разрешилось
    print("Распределение Outcome:")
    print(df["Outcome"].value_counts().to_string())
    print()

    b = binary_subset(df)
    if len(b) < 50:
        print(f"ВНИМАНИЕ: всего {len(b)} бинарных событий. "
              f"Любые выводы ниже статистически шаткие.\n")

    base_p, base_cost = report_baseline(b)

    # категориальные фильтры
    report_categorical(b, "PatternType", base_p, base_cost,
                        "Вид BOF (1=пин, 2=двухсвечной)")
    report_categorical(b, "Dir", base_p, base_cost, "Направление")
    report_categorical(b, "AboveEma", base_p, base_cost, "Close выше EMA (тренд-фильтр)")
    report_categorical(b, "RangeInBand", base_p, base_cost, "Asia-диапазон в полосе 200-600")

    # час как фича
    b_hour = b.copy()
    b_hour["HourBucket"] = pd.cut(b_hour["Hour"], bins=[-1, 8, 11, 14, 24],
                                  labels=["<=8", "8-11", "11-14", ">14"])
    report_categorical(b_hour, "HourBucket", base_p, base_cost, "Час сигнала")

    # числовые фичи по квантилям
    for col in ["BreakoutDepthPct", "RejectQuality", "WickVsBody",
                "AsiaRange", "BarsSinceAsiaEnd", "MaeR"]:
        report_quantile(b, col, base_p, base_cost)

    # одномерный AUC
    report_auc(b, ["BreakoutDepthPct", "RejectQuality", "WickVsBody",
                   "AsiaRange", "EmaDist", "Hour", "BarsSinceAsiaEnd",
                   "PatternType", "AboveEma", "RangeInBand"])

    # многомерно (честная CV)
    try_multivariate(b, ["BreakoutDepthPct", "RejectQuality", "WickVsBody",
                         "AsiaRange", "EmaDist", "Hour", "BarsSinceAsiaEnd",
                         "PatternType", "AboveEma", "RangeInBand"])

    print("=" * 64)
    print("КАК ЧИТАТЬ")
    print("=" * 64)
    print("""\
  - Фильтр полезен, только если он РАЗ-ДЕ-ЛЯ-ЕТ выборку: одна корзина
    заметно прибыльнее базовой, другая — заметно хуже, и в обеих
    достаточно сделок. Если все корзины около базовой линии — фильтр
    это шум (ровно как Score/Regime/Phase в прошлом движке).
  - Сравнивай lift с SE win-rate из базового блока. Lift меньше
    одного-двух SE на полусотне сделок — это, скорее всего, случайность.
  - Ты прогоняешь ~10 фильтров. При таком числе тестов одна-две
    "значимые" корзины появятся чисто случайно (multiple testing).
    Доверяй фильтру, только если edge держится на out-of-sample
    периоде — том же, на котором посыпалась Asia Range Breakout V1.5.
  - CV ROC-AUC около 0.50 => совокупного edge нет; не наращивай фильтры
    поверх сигнала без edge, ищи другой триггер.
""")


if __name__ == "__main__":
    sys.exit(main())
