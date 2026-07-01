#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
carry_backtest.py
-----------------
Тест на РОБАСТНОСТЬ: carry (long spot + short perp), измеренный из
funding-серии, что уже скачана funding_study.py.

Идея робастности: ценовые ноги гасятся, остаётся собранный funding.
Направления нет -> нечему "сломаться в 2026". Проверяем, правда ли это,
тем же режим-сплитом.

Две версии:
  ALWAYS  — всегда short perp: PnL за интервал = +funding (со знаком;
            в минус, когда funding отрицательный).
  COND    — short perp только когда funding > порога; иначе плоско.
            Не платишь funding в медвежьи периоды, но платишь издержку
            на каждом переключении.

ЧЕГО ЭТОТ БЭКТЕСТ НЕ ВИДИТ (читать обязательно):
  - ценовые ноги считаем идеально гасящимися (нет спотовых данных) —
    реальный базисный шум и проскальзывание не учтены;
  - НЕТ толстого левого хвоста: банкротство/заморозка биржи, слом пега,
    устойчивый разворот funding. Главный риск карри невидим для данных.
  - доходность выражена на единицу номинала ОДНОЙ ноги за интервал;
    капиталоэффективность/маржа не моделируются.

Запуск (использует кэш funding_study):
  python carry_backtest.py --symbol BTCUSDT --split 2026-01-02
  python carry_backtest.py --symbol BTCUSDT --split 2026-01-02 --toggle-cost 0.0006
"""

import argparse
import sys
import numpy as np
import pandas as pd


def load_funding(cache, symbol):
    df = pd.read_csv(f"{cache}_{symbol}_funding.csv", parse_dates=["ts"])
    df = df.sort_values("ts").reset_index(drop=True)
    df["day"] = df["ts"].dt.date
    return df


def intervals_per_year(ts):
    dt = ts.diff().dropna().dt.total_seconds().median()
    if not dt or dt <= 0:
        return 1095.0  # дефолт: 8h -> 3/день
    return (365.25 * 24 * 3600) / dt


def metrics(r, per_year, tag):
    r = r.dropna()
    n = len(r)
    if n == 0:
        print(f"  [{tag}] пусто"); return
    cum = r.sum()                       # аддитивно (карри маленький)
    ann = r.mean() * per_year
    vol = r.std() * np.sqrt(per_year)
    sharpe = ann / vol if vol > 0 else 0
    eq = r.cumsum()
    dd = (eq.cummax() - eq).max()       # макс просадка кривой собранного карри
    print(f"  [{tag:>16}] n={n:>5}  итог={cum:>+7.2%}  годовых={ann:>+7.2%}  "
          f"vol={vol:>6.2%}  Sharpe={sharpe:>+5.2f}  maxDD={dd:>6.2%}")


def run_strategy(df, toggle_cost, thr, per_year, tag):
    f = df["funding"].values
    # ALWAYS short perp
    r_always = pd.Series(f, index=df.index)
    # CONDITIONAL: позиция 1 если funding > порога, иначе 0
    pos = (df["funding"] > thr).astype(int)
    toggles = pos.diff().abs().fillna(pos.iloc[0]).astype(float)
    r_cond = pos * df["funding"] - toggles * toggle_cost

    pct_on = pos.mean()
    print(f"\nБЛОК: {tag}")
    metrics(r_always, per_year, "ALWAYS")
    metrics(r_cond, per_year, "COND")
    print(f"  COND держит позицию {pct_on:.1%} времени; "
          f"funding<0 в {(df['funding'] < 0).mean():.1%} интервалов")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--cache", default="funding_cache")
    ap.add_argument("--split", default=None)
    ap.add_argument("--toggle-cost", type=float, default=0.0006,
                    help="издержка одного переключения позиции (обе ноги), доля номинала")
    ap.add_argument("--thr", type=float, default=0.0,
                    help="порог funding для входа COND (0 = держим при любом положительном)")
    args = ap.parse_args()

    df = load_funding(args.cache, args.symbol)
    py = intervals_per_year(df["ts"])
    print(f"Интервалов funding: {len(df)}  (~{py:.0f}/год, шаг ~{24*365.25/py:.1f}ч)")
    print(f"Средний funding/интервал: {df['funding'].mean():+.5f}  "
          f"({df['funding'].mean()*py:+.2%} годовых, если собирать всё)")

    run_strategy(df, args.toggle_cost, args.thr, py, "ВСЯ ИСТОРИЯ")

    if args.split:
        sd = pd.to_datetime(args.split).date()
        is_ = df[df["day"] < sd].reset_index(drop=True)
        oos = df[df["day"] >= sd].reset_index(drop=True)
        run_strategy(is_, args.toggle_cost, args.thr, py, f"IN-SAMPLE  (< {args.split})")
        run_strategy(oos, args.toggle_cost, args.thr, py, f"OUT-OF-SAMPLE  (>= {args.split})")
        print("\n" + "=" * 64)
        print("ЧТО ИСКАТЬ")
        print("=" * 64)
        print("""\
  - РОБАСТНОСТЬ: ALWAYS и/или COND должны остаться в ПЛЮСЕ и на IS, и на
    OOS. Это первая проверка, которую направленные стратегии не прошли.
  - Если ALWAYS на OOS ушёл в минус, а funding<0 стал частым — значит
    в 2026 крауд развернулся в шорт; тогда честная форма это COND
    (сидеть в стороне при отрицательном funding). Но смотри, не съедает
    ли издержка переключений весь карри (строка %времени в позиции).
  - Sharpe тут на одной ноге номинала и БЕЗ хвостового риска — это
    потолок, а не реальность. Реальный Sharpe ниже на величину базиса,
    проскальзывания и (главное) вероятности хвоста, которого в данных нет.
  - Если даже carry не держит знак на OOS — крипто-funding как источник
    робастного края для тебя закрыт, и разговор уходит за пределы Bybit.
""")


if __name__ == "__main__":
    sys.exit(main())
