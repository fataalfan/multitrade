"""Pure position-management helpers (TP Trailing) shared by the scalper engine and tests."""

from __future__ import annotations

from typing import Any, Optional

TP_TRAILING_ID = "tp_trailing"


def resolve_tp_trailing_params(entry: Optional[dict[str, Any]], mode: str) -> Optional[dict[str, float]]:
    """Return TP-trailing parameters for the given trading mode, or None when the skill is OFF.

    `entry` is the registry item of skill `tp_trailing` (see SkillManager.get_registry_entry).
    """
    if not entry or not entry.get("enabled"):
        return None
    is_agg = str(mode).upper() == "AGGRESSIVE"
    if not entry.get("use_in_aggressive" if is_agg else "use_in_conservative"):
        return None

    params = entry.get("params") or {}
    prefix = "agg_" if is_agg else "cons_"
    defaults = (
        {"follow_ratio": 1.0, "lead_points": 150.0, "extend_step_points": 20.0, "max_distance_points": 800.0}
        if is_agg
        else {"follow_ratio": 0.6, "lead_points": 80.0, "extend_step_points": 15.0, "max_distance_points": 300.0}
    )

    def _num(name: str) -> float:
        try:
            return float(params.get(f"{prefix}tp_{name}", defaults[name]))
        except (TypeError, ValueError):
            return defaults[name]

    return {
        "follow_ratio": max(0.0, min(3.0, _num("follow_ratio"))),
        "lead_points": max(0.0, _num("lead_points")),
        "extend_step_points": max(1.0, _num("extend_step_points")),
        "max_distance_points": max(1.0, _num("max_distance_points")),
    }


def compute_tp_trail(
    *,
    side: str,
    bid: float,
    ask: float,
    cur_tp: float,
    sl_gain_price: float,
    point: float,
    digits: int,
    min_stop_dist: float,
    params: dict[str, float],
) -> Optional[float]:
    """Compute a new TP price that follows the market, or None when no TP change is needed.

    - Lockstep: when the SL trailed by `sl_gain_price`, TP moves `sl_gain_price * follow_ratio` the same way.
    - Lead guard: if price is closer to TP than `lead_points`, push TP out so the gap equals `lead_points`
      (only when that is at least `extend_step_points` further than the current TP).
    - Cap: TP never sits farther than `max_distance_points` from the running price.
    - TP is never moved backwards (towards price) by this routine.
    """
    if cur_tp <= 0.0 or point <= 0.0:
        return None

    is_buy = str(side).upper() == "BUY"
    ref = bid if is_buy else ask
    sign = 1.0 if is_buy else -1.0
    gain = max(0.0, float(sl_gain_price))

    lead = params["lead_points"] * point
    step = params["extend_step_points"] * point
    max_dist = params["max_distance_points"] * point

    want = cur_tp + sign * gain * params["follow_ratio"]
    moved_by_lockstep = gain > 0.0 and params["follow_ratio"] > 0.0

    floor_tp = ref + sign * lead
    floor_needed = (floor_tp - want) * sign > 0.0
    if floor_needed:
        want = floor_tp

    # Cap relative to running price, but never retreat behind the current TP.
    cap_tp = ref + sign * max_dist
    if (want - cap_tp) * sign > 0.0:
        want = cap_tp
    if (cur_tp - want) * sign > 0.0:
        want = cur_tp

    improvement = (want - cur_tp) * sign
    if improvement <= 0.0:
        return None
    # Lockstep moves ride along with an SL modify (no extra threshold); guard-only moves need a minimal step.
    if not moved_by_lockstep and improvement < step:
        return None

    new_tp = round(want, digits)
    if (new_tp - cur_tp) * sign <= 0.0:
        return None
    if abs(new_tp - ref) < min_stop_dist:
        return None
    return new_tp


LAYERING_ID = "layering"


def resolve_layering_params(
    entry: Optional[dict[str, Any]], mode: str
) -> Optional[dict[str, float | bool]]:
    """Return Smart Layering (pyramiding) parameters for the active mode, or None when OFF."""
    if not entry or not entry.get("enabled"):
        return None
    is_agg = str(mode).upper() == "AGGRESSIVE"
    if not entry.get("use_in_aggressive" if is_agg else "use_in_conservative"):
        return None

    params = entry.get("params") or {}
    prefix = "agg_" if is_agg else "cons_"
    defaults: dict[str, Any] = (
        {
            "max_layers": 3,
            "step_points": 75.0,
            "min_profit_points": 75.0,
            "lot_scale": 0.75,
            "require_be_locked": True,
            "require_htf_alignment": False,
            "cooldown_seconds": 15.0,
        }
        if is_agg
        else {
            "max_layers": 2,
            "step_points": 120.0,
            "min_profit_points": 120.0,
            "lot_scale": 0.50,
            "require_be_locked": True,
            "require_htf_alignment": True,
            "cooldown_seconds": 25.0,
        }
    )

    def _num(name: str, lo: float, hi: float) -> float:
        try:
            v = float(params.get(f"{prefix}{name}", defaults[name]))
        except (TypeError, ValueError):
            v = float(defaults[name])
        return max(lo, min(hi, v))

    def _flag(name: str) -> bool:
        val = params.get(f"{prefix}{name}", defaults[name])
        if isinstance(val, str):
            return val.strip().lower() in {"1", "true", "yes", "on"}
        return bool(val)

    return {
        "max_layers": float(int(_num("max_layers", 1, 5))),
        "step_points": _num("step_points", 20.0, 2000.0),
        "min_profit_points": _num("min_profit_points", 10.0, 2000.0),
        "lot_scale": _num("lot_scale", 0.20, 1.0),
        "require_be_locked": _flag("require_be_locked"),
        "require_htf_alignment": _flag("require_htf_alignment"),
        "cooldown_seconds": _num("cooldown_seconds", 3.0, 300.0),
    }


def evaluate_layering_opportunity(
    *,
    open_positions: list[dict[str, Any]],
    bid: float,
    ask: float,
    prev_bid: Optional[float],
    prev_ask: Optional[float],
    point: float,
    digits: int,
    volume_min: float,
    volume_max: float,
    volume_step: float,
    be_checker: Any,
    params: dict[str, float | bool],
) -> Optional[dict[str, Any]]:
    """Check whether adding a same-direction pyramid layer is safe and warranted.

    Returns dict(side, lot_size, anchor_low, anchor_high, reason, layer_num) or None.
    """
    if not open_positions or point <= 0.0:
        return None

    sides = {str(p.get("type", "")).upper() for p in open_positions}
    if len(sides) != 1:
        return None
    side = next(iter(sides))
    if side not in {"BUY", "SELL"}:
        return None

    max_layers = int(params["max_layers"])
    if len(open_positions) >= max_layers:
        return None

    if bool(params["require_be_locked"]) and not all(be_checker(p) for p in open_positions):
        return None

    step_px = float(params["step_points"]) * point
    min_prof_pts = float(params["min_profit_points"])
    ref = ask if side == "BUY" else bid

    if side == "BUY":
        if prev_ask is not None and ask < prev_ask:
            return None
        anchor_entry = max(float(p["price_open"]) for p in open_positions)
        moved_px = bid - anchor_entry
    else:
        if prev_bid is not None and bid > prev_bid:
            return None
        anchor_entry = min(float(p["price_open"]) for p in open_positions)
        moved_px = anchor_entry - ask

    if moved_px < step_px or (moved_px / point) < min_prof_pts:
        return None

    # Scale lot relative to the most recent / initial base volume (pyramiding smaller -> safer average)
    base_vol = min(float(p["volume"]) for p in open_positions)
    raw_lot = base_vol * float(params["lot_scale"])
    step = volume_step if volume_step > 0 else 0.01
    scaled = int((raw_lot / step) + 1e-9) * step
    lot_size = round(max(volume_min, min(volume_max, scaled)), 4)

    # SL sits strictly behind running price at half step (never widens total net risk)
    sl_anchor_dist = max(step_px * 0.75, 40.0 * point)
    return {
        "side": side,
        "lot_size": lot_size,
        "layer_num": len(open_positions) + 1,
        "anchor_low": round(ref - sl_anchor_dist, digits),
        "anchor_high": round(ref + sl_anchor_dist, digits),
        "reason": (
            f"Layer #{len(open_positions) + 1}/{max_layers} {side} @ {ref:.2f} "
            f"(+{moved_px / point:.0f} pts dari layer terakhir, lot={lot_size})"
        ),
    }
