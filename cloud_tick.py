"""
Serverless 24/7 Cloud Runner (GitHub Actions -> Private HF State + Free HF Static Dashboard + Discord Alerts).
Runs every 15 minutes on GitHub's cloud servers ($0, zero PC electricity):
  1. Restores `portfolio_state.json` (plus `cloud_runtime.json` tracking acted bars & daily recap date) from private HF dataset.
  2. Pulls fresh live candles from Binance Vision & Yahoo Finance for the active 8-bot roster.
  3. Evaluates stops, Next-Bar-Open entries/exits, kill-switches, and sends Discord Webhook alerts + Daily 19:00 Recap.
  4. Saves updated state back to private HF dataset (`leotest999/paper-trading-state`).
  5. Publishes static JSON snapshots + UI (`index.html`, `state.json`, `candles/*.json`) to Free HF Static Space (`leotest999/paper-trading-desk`).
"""
from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from huggingface_hub import HfApi, hf_hub_download

import config
from bot import QuantIncubationDaemon
from strategies import describe_latest_bar


def replay_bot_bars_since(
    daemon: QuantIncubationDaemon,
    bot_cfg: Dict[str, Any],
    df,
    last_seen_bar_ts: int,
) -> int:
    """Replays every new bar strictly after `last_seen_bar_ts` in chronological order so cron lag never misses a 1h entry/stop."""
    if df is None or df.empty:
        return last_seen_bar_ts

    bid = bot_cfg["bot_id"]
    sym = bot_cfg["symbol"]
    strat_id = bot_cfg["strategy_id"]
    params = bot_cfg["frozen_params"]

    times = df["time"].to_numpy(dtype="int64")
    latest_ts = int(times[-1])
    if last_seen_bar_ts <= 0:
        desc = describe_latest_bar(df, strat_id, params)
        daemon.bot_live_status[bid] = desc
        daemon.live_prices[sym] = desc["live_price"]
        return latest_ts

    # Find indices of bars after last_seen_bar_ts (plus always re-check the final live bar for updates)
    new_idxs = [i for i, t in enumerate(times) if int(t) > last_seen_bar_ts]
    if len(new_idxs) > 48:
        new_idxs = new_idxs[-48:]
    if not new_idxs:
        new_idxs = [len(df) - 1]

    for idx in new_idxs:
        sub_df = df.iloc[: idx + 1]
        desc = describe_latest_bar(sub_df, strat_id, params)
        daemon.bot_live_status[bid] = desc
        daemon.live_prices[sym] = desc["live_price"]
        daemon._evaluate_bot_live_bar(bot_cfg, sub_df, desc)

    return latest_ts


def _load_cloud_runtime(api_token: str, state_repo: str, local_path: Path) -> Dict[str, Any]:
    try:
        dl = hf_hub_download(
            repo_id=state_repo,
            filename="cloud_runtime.json",
            repo_type="dataset",
            token=api_token,
        )
        return json.loads(Path(dl).read_text(encoding="utf-8"))
    except Exception:
        if local_path.exists():
            try:
                return json.loads(local_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}


def run_cloud_cycle(send_startup_ping: bool = False) -> None:
    hf_tok = config.HF_TOKEN
    state_repo = config.HF_STATE_REPO or "leotest999/paper-trading-state"
    space_repo = os.getenv("HF_SPACE_REPO", "leotest999/paper-trading-desk").strip()

    runtime_file = config.BASE_DIR / "cloud_runtime.json"
    rt = _load_cloud_runtime(hf_tok, state_repo, runtime_file) if hf_tok else {}

    daemon = QuantIncubationDaemon(auto_load_portfolio=True)
    daemon.feed_source = "24/7 Cloud Cron (Binance + Yahoo)"
    daemon.ws_connected = True
    daemon.keep_awake_active = False
    # In short-lived GitHub Actions runs, send Discord alerts synchronously so nothing drops on exit
    daemon.notifier.notify_async = daemon.notifier.send_sync

    # Restore previous cloud tick memory BEFORE running live bar check
    daemon.pending_next_open = {str(k): int(v) for k, v in rt.get("pending_next_open", {}).items()}
    daemon.acted_signal_bars = {str(k): int(v) for k, v in rt.get("acted_signal_bars", {}).items()}
    last_seen_bar = {str(k): int(v) for k, v in rt.get("last_seen_bar", {}).items()}
    daemon.last_daily_recap_day = str(rt.get("last_daily_recap_day", ""))
    if rt.get("event_log"):
        # Deduplicate repeated startup "Loaded 8 active bots" entries from earlier runs
        seen_tourn = False
        cleaned_logs = []
        for ev in list(rt["event_log"])[:60]:
            if ev.get("category") == "TOURNAMENT":
                if seen_tourn:
                    continue
                seen_tourn = True
            cleaned_logs.append(ev)
        daemon.event_log = cleaned_logs

    is_first_cloud_boot = not bool(daemon.acted_signal_bars)
    prev_logs = list(daemon.event_log)
    daemon.initialize_lab(force_retournament=False)
    if not is_first_cloud_boot and prev_logs:
        # Keep existing activity log clean instead of repeating "Loaded 8 active bots" every cloud tick
        daemon.event_log = prev_logs

    if not is_first_cloud_boot:
        # Force fresh candle fetch on active roster symbols and replay any missed bars in order!
        import data_vault
        for b in daemon.roster:
            bid, sym, tf = b["bot_id"], b["symbol"], b["timeframe"]
            fresh_df = data_vault.load_or_fetch_candles(sym, tf, max_cache_age_sec=0)
            if not fresh_df.empty:
                daemon.candle_frames[f"{sym}_{tf}"] = fresh_df
                prev_ts = last_seen_bar.get(bid, 0)
                last_seen_bar[bid] = replay_bot_bars_since(daemon, b, fresh_df, prev_ts)
    else:
        for b in daemon.roster:
            df_init = daemon.candle_frames.get(f"{b['symbol']}_{b['timeframe']}")
            if df_init is not None and not df_init.empty:
                last_seen_bar[b["bot_id"]] = int(df_init["time"].iloc[-1])

    daemon._maybe_send_daily_discord_recap()

    if send_startup_ping and daemon.notifier.is_configured:
        eq = daemon.portfolio.get_total_equity(daemon.live_prices)
        daemon.notifier.send_sync(
            "24/7 Cloud Bot Deployed",
            f"Your 8-bot Paper Trading Desk is now running 24/7 in the cloud ($0, PC can stay off).\n"
            f"Live Dashboard: https://leotest999-paper-trading-desk.static.hf.space\n"
            f"Space Page: https://huggingface.co/spaces/leotest999/paper-trading-desk\n"
            f"Current Paper Balance: **${eq:,.2f}**",
        )

    # Save portfolio + cloud runtime state to private HF dataset
    daemon.portfolio.save_state()
    new_rt = {
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "pending_next_open": daemon.pending_next_open,
        "acted_signal_bars": daemon.acted_signal_bars,
        "last_seen_bar": last_seen_bar,
        "last_daily_recap_day": daemon.last_daily_recap_day,
        "event_log": daemon.event_log[:50],
    }
    runtime_file.write_text(json.dumps(new_rt, indent=2), encoding="utf-8")

    if not hf_tok:
        return

    api = HfApi(token=hf_tok)
    api.create_repo(repo_id=state_repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(config.STATE_FILE),
        path_in_repo="portfolio_state.json",
        repo_id=state_repo,
        repo_type="dataset",
        commit_message="Cloud tick portfolio sync",
    )
    api.upload_file(
        path_or_fileobj=str(runtime_file),
        path_in_repo="cloud_runtime.json",
        repo_id=state_repo,
        repo_type="dataset",
        commit_message="Cloud tick runtime sync",
    )

    # Build Static Space bundle (`index.html`, `README.md`, `state.json`, `candles/<bot_id>.json`)
    build_dir = config.BASE_DIR / "_static_space_build"
    if build_dir.exists():
        shutil.rmtree(build_dir)
    (build_dir / "candles").mkdir(parents=True, exist_ok=True)

    # Static Space README
    (build_dir / "README.md").write_text(
        "---\ntitle: Paper Trading Desk\ncolorFrom: gray\ncolorTo: blue\nsdk: static\npinned: false\n---\n",
        encoding="utf-8",
    )
    shutil.copyfile(str(config.STATIC_DIR / "index.html"), str(build_dir / "index.html"))

    full_snap = daemon.get_state_snapshot(include_candles=True)
    full_snap["cloud_static_mode"] = True
    # Never expose even a partial Discord webhook URL in the public static snapshot
    full_snap["discord_masked"] = "Private (configured)" if full_snap.get("discord_configured") else ""
    (build_dir / "state.json").write_text(json.dumps(full_snap), encoding="utf-8")

    # Pre-generate chart candles for all 24 graduated bots + active roster so clicking any row on the static cloud site works instantly!
    import data_vault
    all_cands = daemon.tournament_report.get("all_candidates", [])
    for c in all_cands:
        if not (c["graduated"] or c.get("selected_for_incubation")):
            continue
        key = f"{c['symbol']}_{c['timeframe']}"
        if key not in daemon.candle_frames:
            df_c = data_vault.load_or_fetch_candles(c["symbol"], c["timeframe"])
            if not df_c.empty:
                daemon.candle_frames[key] = df_c
        c_bars = daemon._build_chart_candles(c)
        c_live = daemon.bot_live_status.get(c["bot_id"])
        if not c_live and key in daemon.candle_frames:
            from strategies import describe_latest_bar
            c_live = describe_latest_bar(daemon.candle_frames[key], c["strategy_id"], c["frozen_params"])
        (build_dir / "candles" / f"{c['bot_id']}.json").write_text(
            json.dumps({"bot": c, "live": c_live, "candles": c_bars}),
            encoding="utf-8",
        )

    api.create_repo(repo_id=space_repo, repo_type="space", space_sdk="static", private=False, exist_ok=True)
    api.upload_folder(
        folder_path=str(build_dir),
        repo_id=space_repo,
        repo_type="space",
        commit_message=f"Update live desk snapshot ({new_rt['updated_at_utc']})",
    )
    shutil.rmtree(build_dir, ignore_errors=True)
    print("Cloud cycle synced to", space_repo)


if __name__ == "__main__":
    ping_flag = os.getenv("SEND_STARTUP_PING", "").strip() == "1"
    run_cloud_cycle(send_startup_ping=ping_flag)
