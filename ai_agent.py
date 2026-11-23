"""
Gemini 4 Argon AI Validation & Market Regime Reasoning Engine.
Queries Google GenAI (`google-genai`) only on candidate signals or regime checks to preserve quota,
with a deterministic multi-factor quantitative scoring engine fallback when no API key is configured.
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import config

try:
    from google import genai
    from google.genai import types as genai_types
    HAS_GENAI_SDK = True
except Exception:
    HAS_GENAI_SDK = False


SYSTEM_PROMPT = """You are the Argon 4 Crypto Trading AI Validator.
You receive live market data for a candidate 9/21 EMA trend crossover trade.
Evaluate whether the trend is strong enough, volume is healthy, and the 1:3 risk-to-reward Stop-Loss and Take-Profit levels make sense.
Explain your decision in 1-2 sentences of clear, plain English that a regular person can immediately understand.

Return ONLY valid JSON with no Markdown formatting or code fences matching this exact schema:
{
  "action": "APPROVE" | "REJECT",
  "confidence": <integer 0-100>,
  "reason": "<clear, plain-English 1-2 sentence explanation of why this trade is approved or rejected>",
  "recommended_stop_loss": <float>,
  "recommended_take_profit": <float>
}"""


class ArgonAIAgent:
    def __init__(self) -> None:
        self.api_key = config.GEMINI_API_KEY
        self.model_name = config.GEMINI_MODEL
        self.client: Optional[Any] = None
        self.thoughts: List[Dict[str, Any]] = []
        self.last_regime_check_ts = 0.0

        if HAS_GENAI_SDK:
            try:
                if self.api_key:
                    self.client = genai.Client(
                        api_key=self.api_key,
                        http_options=genai_types.HttpOptions(timeout=12000),
                    )
                    mode_desc = f"Google Gemini API Key ({self.model_name})"
                else:
                    self.client = genai.Client(
                        vertexai=True,
                        project=config.VERTEX_PROJECT,
                        location=config.VERTEX_LOCATION,
                        http_options=genai_types.HttpOptions(timeout=12000),
                    )
                    mode_desc = f"Vertex AI ({self.model_name} @ {config.VERTEX_PROJECT}/{config.VERTEX_LOCATION})"
                self.add_thought(
                    "SYSTEM",
                    f"AI Brain connected to live {mode_desc}. Only approving trades with {config.AI_MIN_CONFIDENCE}%+ confidence.",
                    confidence=100,
                )
            except Exception as exc:
                self.client = None
                self.add_thought(
                    "SYSTEM",
                    f"Vertex/Gemini client fallback engaged ({exc}); using built-in Argon 4 Smart Scoring Engine.",
                    confidence=90,
                )
        else:
            self.add_thought(
                "SYSTEM",
                "Argon 4 Smart Scoring Engine is active and ready.",
                confidence=95,
            )

    def add_thought(
        self,
        category: str,
        message: str,
        confidence: Optional[int] = None,
        action: Optional[str] = None,
    ) -> Dict[str, Any]:
        friendly_cat = {
            "SYSTEM": "Bot Status",
            "AI_VALIDATION": "Trade Check",
            "EXECUTION": "Trade Action",
            "RISK_ENGINE": "Safety & Profit",
            "REGIME_CHECK": "Market Update",
            "BACKTEST": "History Test",
            "SCANNER": "Best Coin Finder",
        }.get(category, category)

        entry = {
            "id": f"TH-{int(time.time() * 1000) % 1000000}",
            "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
            "category": category,
            "category_plain": friendly_cat,
            "action": action,
            "confidence": confidence,
            "message": message,
        }
        self.thoughts.insert(0, entry)
        self.thoughts = self.thoughts[:60]
        return entry

    def build_request_payload(
        self,
        symbol: str,
        timeframe: str,
        signal_eval: Dict[str, Any],
        candles: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        ind = signal_eval.get("indicators", {})
        levels = signal_eval.get("levels", {})
        last_20 = [
            {
                "open": round(float(c["open"]), 2),
                "high": round(float(c["high"]), 2),
                "low": round(float(c["low"]), 2),
                "close": round(float(c["close"]), 2),
                "volume": round(float(c["volume"]), 2),
            }
            for c in candles[-20:]
        ]
        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "current_price": ind.get("price", 0.0),
            "signal": signal_eval.get("signal", "NONE"),
            "side": signal_eval.get("side") or signal_eval.get("bias_side", "LONG"),
            "adx_14": ind.get("adx_14", 0.0),
            "rsi_14": ind.get("rsi_14", 50.0),
            "indicators": ind,
            "proposed_levels": {
                "stop_loss": levels.get("stop_loss", 0.0),
                "scale_out_2r": levels.get("scale_out_2r", 0.0),
                "take_profit_3r": levels.get("take_profit_3r", 0.0),
            },
            "last_20_candles_summary": last_20,
        }

    def validate_trade(
        self,
        symbol: str,
        timeframe: str,
        signal_eval: Dict[str, Any],
        candles: List[Dict[str, Any]],
        fast_mode: bool = False,
    ) -> Dict[str, Any]:
        """
        Validates a candidate trade signal using Gemini API (if configured and not in fast_mode)
        or the Argon 4 Quantitative Multi-Factor Scoring Engine.
        Returns strict schema:
          {"action": "APPROVE" | "REJECT", "confidence": int, "reason": str, "recommended_stop_loss": float, "recommended_take_profit": float}
        """
        payload = self.build_request_payload(symbol, timeframe, signal_eval, candles)
        side_word = "BUY (Long)" if payload["side"] == "LONG" else "SELL (Short)"

        if self.client is not None and not fast_mode:
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=json.dumps(payload),
                    config=genai_types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.15,
                        response_mime_type="application/json",
                    ),
                )
                raw_text = (response.text or "").strip()
                raw_text = re.sub(r"^```(?:json)?|```$", "", raw_text, flags=re.MULTILINE).strip()
                m_json = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
                if m_json:
                    raw_text = m_json.group(0)
                parsed = json.loads(raw_text)

                action = str(parsed.get("action", "REJECT")).upper()
                if action not in ("APPROVE", "REJECT"):
                    action = "REJECT"
                confidence = int(max(0, min(100, int(parsed.get("confidence", 0)))))
                reason = str(parsed.get("reason", "AI validation completed."))
                rec_sl = float(parsed.get("recommended_stop_loss", payload["proposed_levels"]["stop_loss"]))
                rec_tp = float(parsed.get("recommended_take_profit", payload["proposed_levels"]["take_profit_3r"]))

                if confidence < config.AI_MIN_CONFIDENCE:
                    action = "REJECT"

                result = {
                    "action": action,
                    "confidence": confidence,
                    "reason": reason,
                    "recommended_stop_loss": round(rec_sl, 4),
                    "recommended_take_profit": round(rec_tp, 4),
                    "source": f"Gemini ({self.model_name})",
                }
                self.add_thought(
                    "AI_VALIDATION",
                    f"[{symbol} {side_word}] {action}D ({confidence}% confidence): {reason}",
                    confidence=confidence,
                    action=action,
                )
                return result
            except Exception as exc:
                self.add_thought(
                    "SYSTEM",
                    f"Cloud Gemini call unavailable ({exc}); using built-in Argon 4 Smart Scoring Engine.",
                    confidence=85,
                )

        result = self._quantitative_heuristic_validation(payload, signal_eval)
        self.add_thought(
            "AI_VALIDATION",
            f"[{symbol} {side_word}] {result['action']}D ({result['confidence']}% confidence): {result['reason']}",
            confidence=result["confidence"],
            action=result["action"],
        )
        return result

    def _quantitative_heuristic_validation(
        self, payload: Dict[str, Any], signal_eval: Dict[str, Any]
    ) -> Dict[str, Any]:
        ind = payload.get("indicators", {})
        levels = payload.get("proposed_levels", {})
        side = payload.get("side", "LONG")
        side_word = "BUY" if side == "LONG" else "SHORT"

        price = float(ind.get("price", 0.0))
        adx = float(ind.get("adx_14", 0.0))
        adx_slope = float(ind.get("adx_slope", 0.0))
        plus_di = float(ind.get("plus_di", 0.0))
        minus_di = float(ind.get("minus_di", 0.0))
        rsi = float(ind.get("rsi_14", 50.0))
        rvol = float(ind.get("rvol_3bar_max", ind.get("rvol_20", 1.0)))
        ema_200 = float(ind.get("ema_200", price))
        vwap = float(ind.get("vwap", price))

        score = 62
        positives: List[str] = []
        warnings: List[str] = []

        # 1. ADX & Slope scoring
        if adx >= 28.0:
            score += 12
            positives.append(f"strong trend momentum (Strength {adx:.0f})")
        elif adx >= config.ADX_CHOP_THRESHOLD:
            score += 7
            positives.append(f"clear trend above chop zone (Strength {adx:.0f})")
        else:
            score -= 20
            warnings.append(f"market is too choppy (Strength {adx:.0f})")

        if adx_slope > 0:
            score += 6
            positives.append("trend is gaining speed")

        # 2. Directional Index alignment
        di_spread = (plus_di - minus_di) if side == "LONG" else (minus_di - plus_di)
        if di_spread >= 8.0:
            score += 8
            positives.append(f"{'buyers' if side == 'LONG' else 'sellers'} are strongly in control")
        elif di_spread > 0:
            score += 4
        else:
            score -= 15
            warnings.append("opposing pressure is too high")

        # 3. Institutional VWAP + 200 EMA alignment
        if side == "LONG":
            if price >= ema_200 and price >= vwap:
                score += 9
                positives.append("price is above long-term support & fair value")
            elif price >= ema_200 or price >= vwap:
                score += 4
                positives.append("price is reclaiming key support")
            else:
                score -= 12
                warnings.append("price is below major long-term trend lines")
        else:
            if price <= ema_200 and price <= vwap:
                score += 9
                positives.append("price is below long-term trend & fair value")
            elif price <= ema_200 or price <= vwap:
                score += 4
                positives.append("price broke below support")
            else:
                score -= 12
                warnings.append("price is still above major support")

        # 4. Volume confirmation
        if rvol >= 1.5:
            score += 8
            positives.append(f"high trading volume ({rvol:.1f}x normal)")
        elif rvol >= config.RVOL_MIN_THRESHOLD:
            score += 4
            positives.append(f"healthy trading volume ({rvol:.1f}x normal)")
        else:
            score -= 10
            warnings.append(f"trading volume is too quiet ({rvol:.1f}x normal)")

        # 5. RSI Headroom check
        if side == "LONG":
            if config.RSI_LONG_MIN <= rsi <= config.RSI_LONG_MAX:
                score += 5
            else:
                score -= 12
                warnings.append(f"buyer energy (RSI {rsi:.0f}) is stretched")
        else:
            if config.RSI_SHORT_MIN <= rsi <= config.RSI_SHORT_MAX:
                score += 5
            else:
                score -= 12
                warnings.append(f"seller energy (RSI {rsi:.0f}) is stretched")

        confidence = int(max(15, min(98, score)))
        action = "APPROVE" if confidence >= config.AI_MIN_CONFIDENCE else "REJECT"

        if action == "APPROVE":
            why = ", ".join(positives[:3]) if positives else "clean trend setup"
            reason = (
                f"Approved {side_word} trade: {why}. Risking 1 part to make 3 parts "
                f"(Safety Stop at ${levels.get('stop_loss', 0):.2f}, Profit Goal at ${levels.get('take_profit_3r', 0):.2f})."
            )
        else:
            why = ", ".join(warnings[:3]) if warnings else "setup confidence is below 75%"
            reason = f"Skipped {side_word} trade to protect your balance because {why}."

        return {
            "action": action,
            "confidence": confidence,
            "reason": reason,
            "recommended_stop_loss": float(levels.get("stop_loss", 0.0)),
            "recommended_take_profit": float(levels.get("take_profit_3r", 0.0)),
            "source": "Argon 4 Quant Engine",
        }

    def analyze_market_regime(
        self,
        symbol: str,
        timeframe: str,
        signal_eval: Dict[str, Any],
        force: bool = False,
    ) -> Optional[Dict[str, Any]]:
        now = time.time()
        if not force and (now - self.last_regime_check_ts) < config.AI_REGIME_CHECK_INTERVAL_SEC:
            return None

        self.last_regime_check_ts = now
        ind = signal_eval.get("indicators", {})
        if not ind:
            return None

        price = ind.get("price", 0.0)
        regime_plain = ind.get("regime_plain") or ind.get("regime", "Scanning")
        plain_english = signal_eval.get("plain_english") or signal_eval.get("reason", "")

        msg = f"[{symbol} {timeframe}] ${price:.2f} — {regime_plain}. {plain_english}"
        adx = float(ind.get("adx_14", 0.0))
        conf = int(min(96, max(40, 50 + int(adx))))
        return self.add_thought("REGIME_CHECK", msg, confidence=conf)
