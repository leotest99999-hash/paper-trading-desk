"""
Anti-Overfitting Research Lab: 70/30 Out-of-Sample Split, 4-Fold Walk-Forward, & Diversified Roster Builder.
Evaluates 90 (Asset, Timeframe, Strategy) candidates across 4 Macro Buckets:
  - CRYPTO (BTC, ETH, SOL, BNB, XRP)
  - AI_TECH (NVDA, AMD, TSM, META, GOOGL, MSFT)
  - INDEX_ETF (QQQ, SPY)
  - HARD_ASSET (GLD, SLV)
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

import config
import data_vault
from risk_engine import run_causal_backtest
from strategies import STRATEGIES, compute_core_features, generate_signals


def _train_objective_score(bt: Dict[str, Any], min_trades: int = 8) -> float:
    if bt["total_trades"] < min_trades or bt["net_return_pct"] <= 0:
        return -999.0 + float(bt["net_return_pct"])
    pf_capped = min(float(bt["profit_factor"]), 4.0)
    calmar_capped = min(float(bt["calmar_ratio"]), 6.0)
    dd_penalty = max(0.0, abs(float(bt["max_drawdown_pct"])) - 15.0) * 0.25
    return (calmar_capped * 1.5) + (pf_capped * 1.2) + (float(bt["sharpe_ratio"]) * 0.8) - dd_penalty


def _slice_with_warmup(
    full_df: pd.DataFrame,
    full_sig: pd.DataFrame,
    start_idx: int,
    end_idx: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub_df = full_df.iloc[start_idx:end_idx].reset_index(drop=True)
    sub_sig = full_sig.iloc[start_idx:end_idx].reset_index(drop=True)
    return sub_df, sub_sig


def evaluate_strategy_on_asset(
    symbol: str,
    timeframe: str,
    strategy_id: str,
    df: pd.DataFrame,
    risk_per_trade_pct: float = 0.015,
    precomputed_closed_feat: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Runs full 70/30 In-Sample -> Out-of-Sample + 4-Fold Anchored Walk-Forward validation
    for one (symbol, timeframe, strategy_id) combination.
    """
    asset = config.ASSETS[symbol]
    spec = STRATEGIES[strategy_id]

    closed_df = df[df["closed"]].reset_index(drop=True) if "closed" in df.columns else df.copy()
    n = len(closed_df)
    split_idx = int(n * config.TRAIN_SPLIT_RATIO)

    min_train_trades = 6 if timeframe == "1d" else 10
    min_oos_trades = 3 if timeframe == "1d" else 5

    # `compute_core_features` is 100% forward-causal (`iloc[:k]` depends strictly on bars < k)
    full_feat = precomputed_closed_feat if precomputed_closed_feat is not None else compute_core_features(closed_df)

    # 1. Tune 3x3 parameter grid STRICTLY on the first 70% In-Sample Training Set (`[:split_idx]`)
    train_df = closed_df.iloc[:split_idx].reset_index(drop=True)
    train_feat = full_feat.iloc[:split_idx].reset_index(drop=True)

    grid_scores: List[tuple[float, Dict[str, Any], Dict[str, Any]]] = []
    profitable_neighbors = 0

    for params in spec.param_grid:
        sig_train = generate_signals(train_df, strategy_id, params, precomputed_features=train_feat)
        bt_train = run_causal_backtest(
            train_df,
            sig_train,
            asset=asset,
            timeframe=timeframe,
            initial_balance=config.INITIAL_BALANCE_USD,
            risk_per_trade_pct=risk_per_trade_pct,
        )
        if bt_train["net_return_pct"] > 0 and bt_train["profit_factor"] > 1.05 and bt_train["total_trades"] >= max(3, min_train_trades // 2):
            profitable_neighbors += 1
        score = _train_objective_score(bt_train, min_trades=min_train_trades)
        grid_scores.append((score, params, bt_train))

    grid_scores.sort(key=lambda x: x[0], reverse=True)
    _, best_params, best_train_bt = grid_scores[0]
    neighbor_stability = profitable_neighbors / max(len(spec.param_grid), 1)

    # 2. Evaluate Frozen `best_params` once on the Untouched 30% Out-of-Sample Holdout
    full_sig = generate_signals(closed_df, strategy_id, best_params, precomputed_features=full_feat)
    oos_df, oos_sig = _slice_with_warmup(closed_df, full_sig, split_idx, n)

    oos_bt = run_causal_backtest(
        oos_df,
        oos_sig,
        asset=asset,
        timeframe=timeframe,
        initial_balance=config.INITIAL_BALANCE_USD,
        risk_per_trade_pct=risk_per_trade_pct,
    )

    # 3. 4-Fold Anchored Walk-Forward Validation
    wf_start = min(220, n // 4)
    wf_span = n - wf_start
    fold_size = wf_span // (config.WALK_FORWARD_FOLDS + 1)
    wf_folds_out: List[Dict[str, Any]] = []
    wf_profitable_folds = 0

    for fold_idx in range(config.WALK_FORWARD_FOLDS):
        f_train_end = wf_start + fold_size * (fold_idx + 1)
        f_test_end = n if fold_idx == (config.WALK_FORWARD_FOLDS - 1) else (f_train_end + fold_size)
        if f_test_end - f_train_end < 20:
            continue

        sub_train_df = closed_df.iloc[:f_train_end].reset_index(drop=True)
        sub_train_feat = full_feat.iloc[:f_train_end].reset_index(drop=True)
        best_f_score = -1e9
        best_f_params = spec.default_params
        for p_cand in spec.param_grid:
            s_tr = generate_signals(sub_train_df, strategy_id, p_cand, precomputed_features=sub_train_feat)
            b_tr = run_causal_backtest(
                sub_train_df, s_tr, asset=asset, timeframe=timeframe, risk_per_trade_pct=risk_per_trade_pct
            )
            sc = _train_objective_score(b_tr, min_trades=max(3, min_train_trades // 2))
            if sc > best_f_score:
                best_f_score = sc
                best_f_params = p_cand

        prefix_df = closed_df.iloc[:f_test_end].reset_index(drop=True)
        prefix_feat = full_feat.iloc[:f_test_end].reset_index(drop=True)
        prefix_sig = generate_signals(prefix_df, strategy_id, best_f_params, precomputed_features=prefix_feat)
        f_oos_df, f_oos_sig = _slice_with_warmup(prefix_df, prefix_sig, f_train_end, f_test_end)
        f_oos_bt = run_causal_backtest(
            f_oos_df, f_oos_sig, asset=asset, timeframe=timeframe, risk_per_trade_pct=risk_per_trade_pct
        )
        if f_oos_bt["net_return_pct"] > 0:
            wf_profitable_folds += 1

        wf_folds_out.append({
            "fold": fold_idx + 1,
            "start_date": datetime.fromtimestamp(int(f_oos_df["time"].iloc[0]), tz=timezone.utc).strftime("%Y-%m-%d"),
            "end_date": datetime.fromtimestamp(int(f_oos_df["time"].iloc[-1]), tz=timezone.utc).strftime("%Y-%m-%d"),
            "params": best_f_params,
            "trades": f_oos_bt["total_trades"],
            "net_return_pct": f_oos_bt["net_return_pct"],
            "max_drawdown_pct": f_oos_bt["max_drawdown_pct"],
            "profit_factor": f_oos_bt["profit_factor"],
            "bh_return_pct": f_oos_bt["buy_and_hold"]["net_return_pct"],
        })

    total_wf_folds = max(len(wf_folds_out), 1)
    wf_pass_ratio = wf_profitable_folds / float(total_wf_folds)

    # 4. Strict Graduation Gate Evaluation (Rule #3)
    bh_oos = oos_bt["buy_and_hold"]
    beats_bh_return = bool(oos_bt["net_return_pct"] >= bh_oos["net_return_pct"])
    beats_bh_calmar = bool(
        oos_bt["calmar_ratio"] >= bh_oos["calmar_ratio"]
        and abs(oos_bt["max_drawdown_pct"]) < abs(bh_oos["max_drawdown_pct"]) * 0.75
    )
    high_efficiency_slot_alpha = bool(
        oos_bt["calmar_ratio"] >= 0.90
        and oos_bt["profit_factor"] >= 1.45
        and abs(oos_bt["max_drawdown_pct"]) <= min(10.0, abs(bh_oos["max_drawdown_pct"]) * 0.40)
    )

    fail_reasons: List[str] = []
    if oos_bt["total_trades"] < min_oos_trades:
        fail_reasons.append(f"Too few unseen trades ({oos_bt['total_trades']} < {min_oos_trades})")
    if oos_bt["net_return_pct"] <= 0:
        fail_reasons.append(f"Lost money in unseen test ({oos_bt['net_return_pct']:+.2f}%)")
    if oos_bt["profit_factor"] < config.OOS_MIN_PROFIT_FACTOR:
        fail_reasons.append(f"Profit ratio too low ({oos_bt['profit_factor']:.2f} < {config.OOS_MIN_PROFIT_FACTOR})")
    if abs(oos_bt["max_drawdown_pct"]) > config.OOS_MAX_DRAWDOWN_PCT:
        fail_reasons.append(f"Max drop too deep ({oos_bt['max_drawdown_pct']:.2f}%)")
    if neighbor_stability < config.OOS_MIN_NEIGHBOR_PASS_RATIO:
        fail_reasons.append(f"Fragile settings ({neighbor_stability * 100:.0f}% nearby worked)")
    if wf_pass_ratio < 0.50:
        fail_reasons.append(f"Inconsistent across periods ({wf_profitable_folds}/{total_wf_folds} won)")
    if not (beats_bh_return or beats_bh_calmar or high_efficiency_slot_alpha):
        fail_reasons.append(
            f"Did not beat holding ({oos_bt['net_return_pct']:+.1f}% vs {bh_oos['net_return_pct']:+.1f}%)"
        )

    graduated = len(fail_reasons) == 0

    rank_score = (
        (min(oos_bt["calmar_ratio"], 5.0) * 20.0)
        + (min(oos_bt["profit_factor"], 4.0) * 18.0)
        + (wf_pass_ratio * 25.0)
        + (neighbor_stability * 15.0)
        + (10.0 if beats_bh_return else 0.0)
    )

    oos_start_str = datetime.fromtimestamp(int(oos_df["time"].iloc[0]), tz=timezone.utc).strftime("%Y-%m-%d")
    oos_end_str = datetime.fromtimestamp(int(oos_df["time"].iloc[-1]), tz=timezone.utc).strftime("%Y-%m-%d")
    train_start_str = datetime.fromtimestamp(int(train_df["time"].iloc[0]), tz=timezone.utc).strftime("%Y-%m-%d")

    if graduated:
        verdict_plain = (
            f"Passed: +{oos_bt['net_return_pct']:.1f}% net ({oos_bt['max_drawdown_pct']:.1f}% max drop vs "
            f"{bh_oos['max_drawdown_pct']:.1f}% holding drop), {wf_profitable_folds}/{total_wf_folds} periods green."
        )
    else:
        verdict_plain = "Rejected: " + "; ".join(fail_reasons[:2])

    kill_dd_limit_pct = round(
        max(config.BOT_MIN_KILL_DD_PCT, abs(oos_bt["max_drawdown_pct"]) * config.BOT_EDGE_DECAY_DD_MULT),
        2,
    )

    return {
        "bot_id": f"{symbol}_{timeframe}_{strategy_id}",
        "symbol": symbol,
        "asset_label": asset.label,
        "asset_class": asset.asset_class,
        "bucket": asset.bucket,
        "timeframe": timeframe,
        "strategy_id": strategy_id,
        "strategy_name": spec.name,
        "strategy_family": spec.family,
        "strategy_summary": spec.summary_plain,
        "frozen_params": best_params,
        "graduated": graduated,
        "rank_score": round(float(rank_score), 2),
        "verdict_plain": verdict_plain,
        "fail_reasons": fail_reasons,
        "neighbor_stability_pct": round(neighbor_stability * 100.0, 1),
        "walk_forward_pass_str": f"{wf_profitable_folds}/{total_wf_folds}",
        "walk_forward_pass_ratio": round(wf_pass_ratio, 2),
        "walk_forward_folds": wf_folds_out,
        "kill_dd_limit_pct": kill_dd_limit_pct,
        "window_dates": {
            "train_start": train_start_str,
            "oos_start": oos_start_str,
            "oos_end": oos_end_str,
            "total_bars": n,
            "oos_bars": len(oos_df),
        },
        "in_sample": {
            "trades": best_train_bt["total_trades"],
            "win_rate": best_train_bt["win_rate"],
            "profit_factor": best_train_bt["profit_factor"],
            "net_return_pct": best_train_bt["net_return_pct"],
            "cagr_pct": best_train_bt["cagr_pct"],
            "max_drawdown_pct": best_train_bt["max_drawdown_pct"],
            "calmar_ratio": best_train_bt["calmar_ratio"],
            "bh_return_pct": best_train_bt["buy_and_hold"]["net_return_pct"],
            "bh_max_dd_pct": best_train_bt["buy_and_hold"]["max_drawdown_pct"],
        },
        "out_of_sample": {
            "trades": oos_bt["total_trades"],
            "win_rate": oos_bt["win_rate"],
            "profit_factor": oos_bt["profit_factor"],
            "net_pnl": oos_bt["net_pnl"],
            "net_return_pct": oos_bt["net_return_pct"],
            "cagr_pct": oos_bt["cagr_pct"],
            "max_drawdown_pct": oos_bt["max_drawdown_pct"],
            "calmar_ratio": oos_bt["calmar_ratio"],
            "sharpe_ratio": oos_bt["sharpe_ratio"],
            "exposure_pct": oos_bt["exposure_pct"],
            "total_fees_paid": oos_bt["total_fees_paid"],
            "beats_bh_return": beats_bh_return,
            "beats_bh_calmar": beats_bh_calmar,
            "bh_return_pct": bh_oos["net_return_pct"],
            "bh_cagr_pct": bh_oos["cagr_pct"],
            "bh_max_dd_pct": bh_oos["max_drawdown_pct"],
            "bh_calmar_ratio": bh_oos["calmar_ratio"],
            "equity_curve": oos_bt["equity_curve"],
            "bh_equity_curve": bh_oos["equity_curve"],
            "recent_trades": oos_bt["trades"][-20:],
        },
    }


def select_uncorrelated_roster(candidates: List[Dict[str, Any]], max_bots: int = config.MAX_ROSTER_BOTS) -> List[Dict[str, Any]]:
    """
    Builds a genuinely uncorrelated Multi-Bot Roster (Rule #4):
      1. Pass 1: Pick the #1 graduated bot from EACH macro bucket (`HARD_ASSET`, `CRYPTO`, `AI_TECH`, `INDEX_ETF`)
         so Gold/Silver, Crypto, AI Stocks, and Index ETFs are all represented.
      2. Pass 2: Ensure at least 2 faster (`1h`/`4h`) graduated bots and at least 1 `MEAN_REVERSION` dip-buyer
         are included so the desk has both weekly trade activity and uncorrelated dip-buying.
      3. Pass 3: Fill remaining slots by highest `rank_score`, never repeating the same `(symbol, strategy_family)`.
    """
    graduated = [c for c in candidates if c["graduated"]]
    graduated.sort(key=lambda x: x["rank_score"], reverse=True)
    if not graduated:
        return []

    selected: List[Dict[str, Any]] = []
    selected_ids: set[str] = set()
    seen_sym_fam: set[tuple[str, str]] = set()

    def _try_add(cand: Dict[str, Any]) -> bool:
        if len(selected) >= max_bots or cand["bot_id"] in selected_ids:
            return False
        sf = (cand["symbol"], cand["strategy_family"])
        if sf in seen_sym_fam:
            return False
        selected.append(cand)
        selected_ids.add(cand["bot_id"])
        seen_sym_fam.add(sf)
        return True

    # Pass 1: Top winner from each distinct macro bucket
    for target_bucket in ("HARD_ASSET", "CRYPTO", "AI_TECH", "INDEX_ETF"):
        match = next((c for c in graduated if c.get("bucket") == target_bucket), None)
        if match:
            _try_add(match)

    # Pass 2A: Ensure at least 1 MEAN_REVERSION bot if graduated
    if not any(s["strategy_family"] == "MEAN_REVERSION" for s in selected):
        mr_match = next((c for c in graduated if c["strategy_family"] == "MEAN_REVERSION"), None)
        if mr_match:
            _try_add(mr_match)

    # Pass 2B: Ensure at least 2 faster (`1h` or `4h`) graduated bots so incubation gets regular live trades
    fast_count = sum(1 for s in selected if s["timeframe"] in ("1h", "4h"))
    for c in graduated:
        if fast_count >= 2 or len(selected) >= max_bots:
            break
        if c["timeframe"] in ("1h", "4h") and _try_add(c):
            fast_count += 1

    # Pass 3: Fill remaining slots up to `max_bots` by rank score (preferring unseen symbols first)
    seen_symbols = {s["symbol"] for s in selected}
    for c in graduated:
        if len(selected) >= max_bots:
            break
        if c["symbol"] not in seen_symbols and _try_add(c):
            seen_symbols.add(c["symbol"])

    for c in graduated:
        if len(selected) >= max_bots:
            break
        _try_add(c)

    selected.sort(key=lambda x: x["rank_score"], reverse=True)
    return selected


def simulate_combined_roster_oos(roster: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not roster:
        return {
            "net_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "final_equity": config.INITIAL_BALANCE_USD,
            "bh_basket_return_pct": 0.0,
            "bh_basket_max_dd_pct": 0.0,
            "equity_curve": [],
            "bh_equity_curve": [],
        }

    # Align on the common overlapping OOS window (since 1h covers ~3y -> ~11mo OOS, and 1d covers 5y -> ~18mo OOS)
    series_list = []
    bh_series_list = []
    seen_bh_symbols: set[str] = set()

    for bot in roster:
        oos_curve = bot["out_of_sample"]["equity_curve"]
        if not oos_curve:
            continue
        s = pd.Series(
            {int(pt["time"]) // 86400: float(pt["equity"]) - config.INITIAL_BALANCE_USD for pt in oos_curve}
        )
        s = s[~s.index.duplicated(keep="last")]
        series_list.append(s)

        sym = bot["symbol"]
        if sym not in seen_bh_symbols:
            seen_bh_symbols.add(sym)
            bh_curve = bot["out_of_sample"]["bh_equity_curve"]
            if bh_curve:
                s_bh = pd.Series(
                    {int(pt["time"]) // 86400: float(pt["equity"]) / config.INITIAL_BALANCE_USD for pt in bh_curve}
                )
                s_bh = s_bh[~s_bh.index.duplicated(keep="last")]
                bh_series_list.append(s_bh)

    if not series_list:
        return {
            "net_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "final_equity": config.INITIAL_BALANCE_USD,
            "bh_basket_return_pct": 0.0,
            "bh_basket_max_dd_pct": 0.0,
            "equity_curve": [],
            "bh_equity_curve": [],
        }

    pnl_df = pd.concat(series_list, axis=1).sort_index().ffill().fillna(0.0)
    combined_eq = config.INITIAL_BALANCE_USD + pnl_df.sum(axis=1)
    peaks = combined_eq.cummax()
    dd_series = ((combined_eq - peaks) / peaks) * 100.0

    final_eq = float(combined_eq.iloc[-1])
    net_ret = ((final_eq - config.INITIAL_BALANCE_USD) / config.INITIAL_BALANCE_USD) * 100.0
    max_dd = float(dd_series.min())

    bh_ret = 0.0
    bh_max_dd = 0.0
    bh_curve_out: List[Dict[str, Any]] = []
    if bh_series_list:
        bh_df = pd.concat(bh_series_list, axis=1).reindex(pnl_df.index).ffill().bfill().fillna(1.0)
        # Re-normalize each Buy & Hold asset to 1.0 at the start of the combined chart
        bh_df = bh_df.div(bh_df.iloc[0].replace(0, 1.0), axis=1)
        bh_eq = config.INITIAL_BALANCE_USD * bh_df.mean(axis=1)
        bh_peaks = bh_eq.cummax()
        bh_dd = ((bh_eq - bh_peaks) / bh_peaks) * 100.0
        bh_ret = float(((bh_eq.iloc[-1] - config.INITIAL_BALANCE_USD) / config.INITIAL_BALANCE_USD) * 100.0)
        bh_max_dd = float(bh_dd.min())
        step_bh = max(1, len(bh_eq) // 120)
        bh_curve_out = [
            {"time": int(day_k) * 86400, "equity": round(float(val), 2)}
            for day_k, val in list(bh_eq.items())[::step_bh]
        ]

    step = max(1, len(combined_eq) // 120)
    eq_curve_out = [
        {"time": int(day_k) * 86400, "equity": round(float(val), 2)}
        for day_k, val in list(combined_eq.items())[::step]
    ]

    return {
        "net_return_pct": round(net_ret, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "final_equity": round(final_eq, 2),
        "bh_basket_return_pct": round(bh_ret, 2),
        "bh_basket_max_dd_pct": round(bh_max_dd, 2),
        "equity_curve": eq_curve_out,
        "bh_equity_curve": bh_curve_out,
    }


def run_full_tournament(save_to_disk: bool = True) -> Dict[str, Any]:
    t0 = time.time()
    all_results: List[Dict[str, Any]] = []

    for sym, prof in config.ASSETS.items():
        for tf in prof.default_timeframes:
            df = data_vault.load_or_fetch_candles(sym, tf)
            if df.empty or len(df) < 260:
                continue
            closed_df = df[df["closed"]].reset_index(drop=True) if "closed" in df.columns else df
            pre_feat = compute_core_features(closed_df)
            for strat_id in STRATEGIES:
                res = evaluate_strategy_on_asset(sym, tf, strat_id, df, precomputed_closed_feat=pre_feat)
                all_results.append(res)

    all_results.sort(key=lambda x: (x["graduated"], x["rank_score"]), reverse=True)
    roster = select_uncorrelated_roster(all_results, max_bots=config.MAX_ROSTER_BOTS)
    roster_ids = {r["bot_id"] for r in roster}
    for item in all_results:
        item["selected_for_incubation"] = item["bot_id"] in roster_ids

    combined_oos = simulate_combined_roster_oos(roster)
    elapsed = round(time.time() - t0, 2)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "elapsed_sec": elapsed,
        "train_split_pct": int(config.TRAIN_SPLIT_RATIO * 100),
        "oos_split_pct": int(round((1.0 - config.TRAIN_SPLIT_RATIO) * 100)),
        "walk_forward_folds": config.WALK_FORWARD_FOLDS,
        "total_tested": len(all_results),
        "total_graduated": sum(1 for r in all_results if r["graduated"]),
        "total_rejected": sum(1 for r in all_results if not r["graduated"]),
        "combined_roster_oos": combined_oos,
        "active_roster": roster,
        "all_candidates": all_results,
    }

    if save_to_disk:
        tmp = config.RESEARCH_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tmp.replace(config.RESEARCH_FILE)

    return report


def load_or_run_tournament() -> Dict[str, Any]:
    if config.RESEARCH_FILE.exists():
        try:
            return json.loads(config.RESEARCH_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return run_full_tournament(save_to_disk=True)
