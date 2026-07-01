#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prop_ev.py
----------
Честный EV одной попытки проп-челленджа, на ТВОИХ числах.

Двухфазная модель Монте-Карло:
  ФАЗА 1 (оценка): дойти до profit target раньше, чем упрёшься в
    дневной или общий лимит просадки.
  ФАЗА 2 (финансируемый счёт): где реальные деньги. Та же торговля,
    трейдер периодически выводит свою долю прибыли; счёт умирает при
    пробитии просадки.

Per-trade модель (симметричный барьер, как в наших замерах):
  риск r% на сделку, RR=1 -> выигрыш +r%, проигрыш -r%, минус комиссия.
  Комиссия в % счёта = costR * r  (costR≈0.09 из брейкаут-стади).
  Чистое матожидание на сделку = 2*p_gross*... — считается само.

EV попытки = E[выплата трейдеру] + E[возврат fee] - fee_оценки.

Дефолты — из твоего V1.5 (счёт $10k, daily 4%, total 6% trailing,
риск 1%) и крипто-проп нормы (target 10%, сплит 80%, fee $260,
возврат fee при первой выплате). Подставь точные цифры своей фирмы.

Запуск:
  python prop_ev.py                      # один сценарий (твой эдж)
  python prop_ev.py --scan               # развёртка по win-rate
"""

import argparse
import numpy as np


def simulate(p, n_sim, cfg, rng):
    r = cfg["risk_pct"]
    comm = cfg["costR"] * r
    win, loss = cfg["rr"] * r - comm, r + comm   # в % счёта
    target = cfg["target_pct"]
    maxdd, maxdaily = cfg["total_dd_pct"], cfg["daily_dd_pct"]
    tpd = cfg["trades_per_day"]
    trailing = cfg["trailing"]

    # ---------- ФАЗА 1: оценка ----------
    eq = np.zeros(n_sim); peak = np.zeros(n_sim); daily = np.zeros(n_sim)
    status = np.zeros(n_sim)  # 0 active, 1 pass, -1 fail
    for i in range(cfg["max_eval_trades"]):
        act = status == 0
        if not act.any():
            break
        out = np.where(rng.random(n_sim) < p, win, -loss)
        eq = np.where(act, eq + out, eq)
        daily = np.where(act, daily + out, daily)
        peak = np.maximum(peak, eq)
        dd = (peak - eq) if trailing else (-eq)
        fail = act & ((dd >= maxdd) | (daily <= -maxdaily))
        passed = act & ~fail & (eq >= target)
        status[fail] = -1; status[passed] = 1
        if (i + 1) % tpd == 0:
            daily[:] = 0
    passed_mask = status == 1
    p_pass = passed_mask.mean()

    # ---------- ФАЗА 2: финансируемый счёт ----------
    earn = np.zeros(n_sim)           # доля трейдера, % счёта
    had_payout = np.zeros(n_sim, bool)
    if passed_mask.any():
        idx = np.where(passed_mask)[0]
        m = len(idx)
        eq = np.zeros(m); peak = np.zeros(m); daily = np.zeros(m)
        alive = np.ones(m, bool)
        split = cfg["split"]
        for i in range(cfg["funded_horizon"]):
            if not alive.any():
                break
            out = np.where(rng.random(m) < p, win, -loss)
            eq = np.where(alive, eq + out, eq)
            daily = np.where(alive, daily + out, daily)
            peak = np.maximum(peak, eq)
            dd = (peak - eq) if trailing else (-eq)
            breach = alive & ((dd >= maxdd) | (daily <= -maxdaily))
            alive[breach] = False
            if (i + 1) % cfg["payout_cadence"] == 0:
                pay = alive & (eq > 0)
                w = np.where(pay, eq, 0.0)
                earn[idx] += split * w
                had_payout[idx] |= pay
                eq = np.where(pay, 0.0, eq)
                peak = np.where(pay, 0.0, peak)
            if (i + 1) % tpd == 0:
                daily[:] = 0

    # ---------- EV в долларах ----------
    A = cfg["account"]
    payout_usd = earn / 100.0 * A
    refund_usd = np.where(had_payout & cfg["refund_on_payout"], cfg["fee"], 0.0)
    ev = payout_usd.mean() + refund_usd.mean() - cfg["fee"]
    return {
        "p_pass": p_pass,
        "E_payout": payout_usd.mean(),
        "E_payout_if_funded": payout_usd[passed_mask].mean() if passed_mask.any() else 0.0,
        "ev": ev,
        "net_per_trade": 2 * p * 0 + (p * win - (1 - p) * loss),  # %
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--account", type=float, default=10000)
    ap.add_argument("--fee", type=float, default=260)
    ap.add_argument("--target-pct", type=float, default=10.0)
    ap.add_argument("--total-dd-pct", type=float, default=6.0)
    ap.add_argument("--daily-dd-pct", type=float, default=4.0)
    ap.add_argument("--split", type=float, default=0.80)
    ap.add_argument("--risk-pct", type=float, default=1.0)
    ap.add_argument("--rr", type=float, default=1.0)
    ap.add_argument("--costR", type=float, default=0.09)
    ap.add_argument("--trades-per-day", type=int, default=1)
    ap.add_argument("--winrate", type=float, default=0.525, help="твой gross win-rate")
    ap.add_argument("--trailing", action="store_true", default=True)
    ap.add_argument("--static", dest="trailing", action="store_false")
    ap.add_argument("--no-refund", dest="refund_on_payout", action="store_false", default=True)
    ap.add_argument("--n-sim", type=int, default=40000)
    ap.add_argument("--scan", action="store_true")
    args = ap.parse_args()

    cfg = dict(account=args.account, fee=args.fee, target_pct=args.target_pct,
               total_dd_pct=args.total_dd_pct, daily_dd_pct=args.daily_dd_pct,
               split=args.split, risk_pct=args.risk_pct, rr=args.rr, costR=args.costR,
               trades_per_day=args.trades_per_day, trailing=args.trailing,
               refund_on_payout=args.refund_on_payout,
               max_eval_trades=2000, funded_horizon=504, payout_cadence=21)
    rng = np.random.default_rng(7)

    print(f"Счёт ${cfg['account']:.0f} | fee ${cfg['fee']:.0f} | target {cfg['target_pct']}% | "
          f"total DD {cfg['total_dd_pct']}% ({'trailing' if cfg['trailing'] else 'static'}) | "
          f"daily {cfg['daily_dd_pct']}% | сплит {cfg['split']:.0%} | риск {cfg['risk_pct']}%/сделку | "
          f"RR {cfg['rr']} | costR {cfg['costR']}")
    print(f"Возврат fee при выплате: {'да' if cfg['refund_on_payout'] else 'нет'}\n")

    if args.scan:
        print(f"  {'win-rate':>9} | {'E[R]/сделку':>11} | {'P(пройти)':>10} | "
              f"{'E[выплата|funded]':>17} | {'EV попытки':>11} | {'ROI':>7}")
        for p in [0.50, 0.51, 0.52, 0.525, 0.53, 0.545, 0.56, 0.58, 0.60]:
            res = simulate(p, args.n_sim, cfg, rng)
            roi = res["ev"] / cfg["fee"]
            mark = "  <- твой замер" if abs(p - args.winrate) < 1e-9 else ""
            print(f"  {p:>9.3f} | {res['net_per_trade']:>+10.3f}% | {res['p_pass']:>9.1%} | "
                  f"${res['E_payout_if_funded']:>15.0f} | ${res['ev']:>+9.0f} | {roi:>+6.1%}{mark}")
        print("\nEV попытки = E[выплата] + E[возврат fee] - fee.  ROI = EV / fee.")
        print("Точка безубытка по win-rate — там, где EV пересекает ноль.")
    else:
        res = simulate(args.winrate, args.n_sim, cfg, rng)
        print(f"win-rate {args.winrate:.3f}  (E[R]/сделку {res['net_per_trade']:+.3f}%)")
        print(f"  P(пройти оценку)        : {res['p_pass']:.1%}")
        print(f"  E[выплата | прошёл]     : ${res['E_payout_if_funded']:.0f}")
        print(f"  E[выплата на попытку]   : ${res['E_payout']:.0f}")
        print(f"  EV одной попытки        : ${res['ev']:+.0f}")
        print(f"  ROI на fee              : {res['ev']/cfg['fee']:+.1%}")


if __name__ == "__main__":
    main()
