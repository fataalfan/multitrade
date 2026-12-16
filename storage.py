"""SQLite persistence for cycle journals, PnL snapshots, and Meta-Brain skill proposals."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from models import (
    ClosedTradeRecord,
    ExecutionResult,
    NewsAssessment,
    PnLSnapshot,
    RiskDecision,
    SkillProposal,
    TradeSignal,
)


class _ClosingConnection(sqlite3.Connection):
    """Close SQLite connection deterministically when exiting a ``with`` block."""

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        try:
            return super().__exit__(exc_type, exc, tb)
        finally:
            try:
                self.close()
            except Exception:
                pass


class BotStorage:
    """Lightweight SQLite store for audit logs, PnL curve, and skill evolution."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0, factory=_ClosingConnection)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS news_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS cycle_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    action TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    approved INTEGER NOT NULL,
                    executed INTEGER NOT NULL,
                    dry_run INTEGER NOT NULL,
                    signal_json TEXT NOT NULL,
                    risk_json TEXT NOT NULL,
                    execution_json TEXT
                );

                CREATE TABLE IF NOT EXISTS pnl_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    balance REAL NOT NULL,
                    equity REAL NOT NULL,
                    floating_pnl REAL NOT NULL,
                    daily_realized_pnl REAL NOT NULL,
                    daily_total_pnl REAL NOT NULL,
                    daily_drawdown_pct REAL NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS skill_proposals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    proposal_id TEXT UNIQUE NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    status TEXT NOT NULL,
                    diagnosis TEXT NOT NULL,
                    hypothesis TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS bot_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS used_poi_zones (
                    zone_id TEXT PRIMARY KEY,
                    bias TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS scalp_trades (
                    ticket INTEGER PRIMARY KEY,
                    zone_id TEXT NOT NULL,
                    strategy_category TEXT NOT NULL DEFAULT 'smc',
                    side TEXT NOT NULL,
                    volume REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    initial_sl REAL NOT NULL,
                    tp REAL NOT NULL,
                    opened_at_utc TEXT NOT NULL,
                    closed_at_utc TEXT,
                    close_price REAL,
                    net_pnl REAL,
                    hold_seconds REAL,
                    be_locked INTEGER NOT NULL DEFAULT 0,
                    max_profit_points REAL NOT NULL DEFAULT 0.0,
                    exit_reason TEXT,
                    status TEXT NOT NULL DEFAULT 'OPEN'
                );

                CREATE TABLE IF NOT EXISTS smc_state (
                    key TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS backtest_runs (
                    run_id TEXT PRIMARY KEY,
                    created_at_utc TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    date_from_utc TEXT NOT NULL,
                    date_to_utc TEXT NOT NULL,
                    currency TEXT NOT NULL,
                    initial_equity REAL NOT NULL,
                    final_equity REAL NOT NULL,
                    net_pnl REAL NOT NULL,
                    total_trades INTEGER NOT NULL,
                    wins INTEGER NOT NULL,
                    win_rate_pct REAL NOT NULL,
                    profit_factor REAL NOT NULL,
                    max_drawdown_pct REAL NOT NULL,
                    params_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS backtest_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    ticket INTEGER NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    strategy_category TEXT NOT NULL,
                    volume REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    close_price REAL NOT NULL,
                    net_pnl REAL NOT NULL,
                    opened_at_utc TEXT NOT NULL,
                    closed_at_utc TEXT NOT NULL,
                    hold_seconds REAL NOT NULL,
                    exit_reason TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_status (
                    agent_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    current_task TEXT NOT NULL,
                    last_output TEXT NOT NULL DEFAULT '',
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_lessons (
                    lesson_id TEXT PRIMARY KEY,
                    target_skill_id TEXT NOT NULL,
                    pattern_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    evidence_summary TEXT NOT NULL,
                    rule_adjustment TEXT NOT NULL,
                    auto_applied INTEGER NOT NULL DEFAULT 0,
                    source_tickets_json TEXT NOT NULL DEFAULT '[]',
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS mt5_accounts (
                    account_id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    login INTEGER NOT NULL,
                    password TEXT NOT NULL DEFAULT '',
                    server TEXT NOT NULL,
                    symbol TEXT NOT NULL DEFAULT 'XAUUSD',
                    demo_only INTEGER NOT NULL DEFAULT 1,
                    account_mode TEXT NOT NULL DEFAULT 'AUTO',
                    account_type TEXT NOT NULL DEFAULT 'AUTO',
                    currency TEXT NOT NULL DEFAULT '',
                    is_cent INTEGER NOT NULL DEFAULT 0,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS llm_usage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at_utc TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    purpose TEXT NOT NULL DEFAULT '',
                    model TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_usd REAL NOT NULL DEFAULT 0,
                    estimated INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_llm_usage_time ON llm_usage(created_at_utc);

                CREATE TABLE IF NOT EXISTS agent_reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at_utc TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'REPORT',
                    stance TEXT NOT NULL DEFAULT 'NEUTRAL',
                    conviction REAL NOT NULL DEFAULT 0,
                    veto INTEGER NOT NULL DEFAULT 0,
                    headline TEXT NOT NULL DEFAULT '',
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    cost_usd REAL NOT NULL DEFAULT 0,
                    meeting_id TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_agent_reports_agent ON agent_reports(agent_id, created_at_utc);

                CREATE TABLE IF NOT EXISTS economic_news_events (
                    event_id TEXT PRIMARY KEY,
                    event_time_utc TEXT NOT NULL,
                    category TEXT NOT NULL,
                    title TEXT NOT NULL,
                    country TEXT NOT NULL DEFAULT 'USD',
                    impact TEXT NOT NULL DEFAULT 'High',
                    previous TEXT NOT NULL DEFAULT '',
                    consensus TEXT NOT NULL DEFAULT '',
                    actual TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'feed',
                    updated_at_utc TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_news_events_time ON economic_news_events(event_time_utc, category);

                CREATE TABLE IF NOT EXISTS trade_journals (
                    journal_id TEXT PRIMARY KEY,
                    ticket INTEGER,
                    symbol TEXT NOT NULL DEFAULT 'XAUUSD',
                    side TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'MANUAL',
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    volume REAL NOT NULL DEFAULT 0.0,
                    entry_price REAL,
                    close_price REAL,
                    sl_price REAL,
                    tp_price REAL,
                    actual_outcome TEXT NOT NULL DEFAULT 'OPEN',
                    net_pnl REAL,
                    rr_planned REAL,
                    rr_realized REAL,
                    opened_at_utc TEXT NOT NULL,
                    closed_at_utc TEXT,
                    duration_seconds REAL,
                    market_bias TEXT NOT NULL DEFAULT '',
                    news_condition TEXT NOT NULL DEFAULT '',
                    market_session TEXT NOT NULL DEFAULT '',
                    setup_name TEXT NOT NULL DEFAULT '',
                    entry_reason TEXT NOT NULL DEFAULT '',
                    exit_notes TEXT NOT NULL DEFAULT '',
                    emotion_tag TEXT NOT NULL DEFAULT '',
                    rating INTEGER NOT NULL DEFAULT 0,
                    comment TEXT NOT NULL DEFAULT '',
                    user_edited INTEGER NOT NULL DEFAULT 0,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_trade_journals_opened ON trade_journals(opened_at_utc DESC);
                CREATE INDEX IF NOT EXISTS idx_trade_journals_ticket ON trade_journals(ticket);
                """
            )
            cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(scalp_trades)").fetchall()
            }
            if "strategy_category" not in cols:
                conn.execute(
                    "ALTER TABLE scalp_trades ADD COLUMN strategy_category TEXT NOT NULL DEFAULT 'smc'"
                )
            acc_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(mt5_accounts)").fetchall()
            }
            migrated_mode = False
            if "account_mode" not in acc_cols:
                conn.execute(
                    "ALTER TABLE mt5_accounts ADD COLUMN account_mode TEXT NOT NULL DEFAULT 'AUTO'"
                )
                migrated_mode = True
            if "account_type" not in acc_cols:
                conn.execute(
                    "ALTER TABLE mt5_accounts ADD COLUMN account_type TEXT NOT NULL DEFAULT 'AUTO'"
                )
            if "currency" not in acc_cols:
                conn.execute(
                    "ALTER TABLE mt5_accounts ADD COLUMN currency TEXT NOT NULL DEFAULT ''"
                )
            if "is_cent" not in acc_cols:
                conn.execute(
                    "ALTER TABLE mt5_accounts ADD COLUMN is_cent INTEGER NOT NULL DEFAULT 0"
                )
            if migrated_mode:
                # Heal any pre-existing Real/Live accounts whose demo_only/currency were mislabeled during race
                conn.execute(
                    """
                    UPDATE mt5_accounts
                    SET demo_only = 0,
                        account_mode = 'AUTO',
                        account_type = 'REAL',
                        currency = ''
                    WHERE (LOWER(server) LIKE '%live%' OR LOWER(server) LIKE '%real%' OR LOWER(label) LIKE '%real%')
                      AND LOWER(server) NOT LIKE '%demo%'
                    """
                )
                self._bump_mt5_account_epoch(conn)
            cur_sym = conn.execute(
                """
                UPDATE mt5_accounts
                SET symbol = 'XAUUSD'
                WHERE symbol LIKE '#%' OR LOWER(symbol) LIKE '%goldman%' OR TRIM(symbol) = ''
                """
            )
            if cur_sym.rowcount:
                self._bump_mt5_account_epoch(conn)

    def save_news_assessment(self, assessment: NewsAssessment) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO news_cache (timestamp_utc, payload_json) VALUES (?, ?)",
                (assessment.timestamp_utc, assessment.model_dump_json()),
            )

    def get_latest_news(self) -> Optional[NewsAssessment]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM news_cache ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return NewsAssessment.model_validate_json(row["payload_json"])

    def log_cycle(
        self,
        symbol: str,
        signal: TradeSignal,
        risk: RiskDecision,
        execution: Optional[ExecutionResult],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cycle_runs (
                    timestamp_utc, symbol, action, confidence, approved,
                    executed, dry_run, signal_json, risk_json, execution_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    symbol,
                    signal.action,
                    signal.confidence,
                    1 if risk.approved else 0,
                    1 if (execution and execution.executed) else 0,
                    1 if (execution and execution.dry_run) else 0,
                    signal.model_dump_json(),
                    risk.model_dump_json(),
                    execution.model_dump_json() if execution else None,
                ),
            )

    @staticmethod
    def _decode_cycle_row(r: sqlite3.Row) -> dict[str, Any]:
        sig = json.loads(r["signal_json"]) if r["signal_json"] else {}
        rsk = json.loads(r["risk_json"]) if r["risk_json"] else {}
        exe = json.loads(r["execution_json"]) if r["execution_json"] else None
        approved = bool(r["approved"])
        executed = bool(r["executed"])
        dry_run = bool(r["dry_run"])
        action = str(r["action"] or "WAIT").upper()
        exec_comment = str((exe or {}).get("comment") or "").strip()
        reasoning = str(sig.get("reasoning") or "").strip()
        risk_reason = str(rsk.get("reason") or "").strip()

        if executed:
            status_label = "EXECUTED"
        elif dry_run and approved:
            status_label = "DRY_RUN"
        elif action in {"BUY", "SELL"} and approved and exe is not None and not executed:
            status_label = "EXEC_FAILED"
        elif approved:
            status_label = "APPROVED"
        elif action == "WAIT":
            status_label = "WAIT"
        else:
            status_label = "REJECTED"

        order_reason = reasoning or risk_reason or exec_comment or "-"
        if status_label == "EXEC_FAILED" and exec_comment:
            risk_reason = f"{risk_reason} | MT5: {exec_comment}" if risk_reason else f"MT5: {exec_comment}"

        return {
            "id": int(r["id"]),
            "timestamp_utc": r["timestamp_utc"],
            "symbol": r["symbol"],
            "action": action,
            "confidence": r["confidence"],
            "approved": approved,
            "risk_approved": approved,
            "executed": executed,
            "dry_run": dry_run,
            "status_label": status_label,
            "setup_name": sig.get("setup_name") or "-",
            "h1_bias": sig.get("h1_bias") or "-",
            "m5_structure": sig.get("m5_structure") or "-",
            "m1_trigger": sig.get("m1_trigger") or "-",
            "reasoning": reasoning or "-",
            "risk_reason": risk_reason or "-",
            "lot_size": rsk.get("lot_size"),
            "execution_comment": exec_comment,
            "order_reason": order_reason,
            "signal": sig,
            "risk": rsk,
            "execution": exe,
        }

    def get_recent_cycles(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM cycle_runs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._decode_cycle_row(r) for r in rows]

    def get_daily_cycle_stats(
        self,
        tz_offset_hours: int = 7,
        now_utc: Optional[datetime] = None,
    ) -> dict[str, Any]:
        """Count today's cycle_runs accurately in the account's local timezone."""
        tz = timezone(timedelta(hours=tz_offset_hours))
        ref_now = now_utc or datetime.now(timezone.utc)
        today_local_dt = ref_now.astimezone(tz)
        today_date = today_local_dt.date()
        day_start_utc = datetime(
            today_date.year, today_date.month, today_date.day, tzinfo=tz
        ).astimezone(timezone.utc)
        # Widen SQLite scan by 1 day on each side to safely handle any ISO timestamp format
        scan_from = (day_start_utc - timedelta(days=1)).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT timestamp_utc, action, approved, executed, dry_run
                FROM cycle_runs
                WHERE timestamp_utc >= ?
                ORDER BY id DESC
                """,
                (scan_from,),
            ).fetchall()

        total = executed_cnt = dry_cnt = wait_cnt = rejected_cnt = approved_cnt = 0
        for r in rows:
            ts_raw = str(r["timestamp_utc"] or "")
            if not ts_raw:
                continue
            try:
                dt = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                if dt.astimezone(tz).date() != today_date:
                    continue
            except ValueError:
                continue
            total += 1
            action = str(r["action"] or "WAIT").upper()
            approved = bool(r["approved"])
            executed = bool(r["executed"])
            dry_run = bool(r["dry_run"])
            if executed:
                executed_cnt += 1
            elif dry_run and approved:
                dry_cnt += 1
            elif approved:
                approved_cnt += 1
            elif action == "WAIT":
                wait_cnt += 1
            else:
                rejected_cnt += 1

        return {
            "date": today_date.isoformat(),
            "tz_offset_hours": tz_offset_hours,
            "total_cycles": total,
            "executed_count": executed_cnt,
            "dry_run_count": dry_cnt,
            "approved_count": approved_cnt,
            "wait_count": wait_cnt,
            "rejected_count": rejected_cnt,
        }

    def get_cycles_for_overview(
        self,
        tz_offset_hours: int = 7,
        now_utc: Optional[datetime] = None,
        max_limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Return recent cycles ensuring all of today's cycles (up to 500) are included."""
        stats = self.get_daily_cycle_stats(tz_offset_hours=tz_offset_hours, now_utc=now_utc)
        target_limit = min(500, max(int(max_limit), int(stats["total_cycles"])))
        return self.get_recent_cycles(limit=target_limit)

    def get_last_executed_trade_time(self) -> Optional[datetime]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT timestamp_utc FROM cycle_runs
                WHERE approved = 1 AND (executed = 1 OR dry_run = 1)
                ORDER BY id DESC LIMIT 1
                """
            ).fetchone()
        if row is None:
            return None
        return datetime.fromisoformat(row["timestamp_utc"])

    def save_pnl_snapshot(self, snapshot: PnLSnapshot) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pnl_snapshots (
                    timestamp_utc, balance, equity, floating_pnl,
                    daily_realized_pnl, daily_total_pnl, daily_drawdown_pct, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot.timestamp_utc,
                    snapshot.balance,
                    snapshot.equity,
                    snapshot.floating_pnl,
                    snapshot.daily_realized_pnl,
                    snapshot.daily_total_pnl,
                    snapshot.daily_drawdown_pct,
                    snapshot.model_dump_json(),
                ),
            )

    def get_or_set_daily_start_equity(
        self,
        day_utc: str,
        current_equity: float,
        account_login: Optional[int] = None,
    ) -> float:
        key = (
            f"daily_start_equity:{day_utc}:{int(account_login)}"
            if account_login is not None
            else f"daily_start_equity:{day_utc}"
        )
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM bot_state WHERE key = ?", (key,)).fetchone()
            if row is not None:
                return float(row["value"])
            conn.execute(
                "INSERT INTO bot_state (key, value) VALUES (?, ?)",
                (key, str(current_equity)),
            )
            return current_equity

    def set_daily_start_equity(
        self,
        day_utc: str,
        equity: float,
        account_login: Optional[int] = None,
    ) -> None:
        key = (
            f"daily_start_equity:{day_utc}:{int(account_login)}"
            if account_login is not None
            else f"daily_start_equity:{day_utc}"
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO bot_state (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, str(round(float(equity), 2))),
            )

    def refresh_latest_pnl_drawdown(
        self,
        *,
        account_login: Optional[int],
        today_local: str,
        tz_offset_hours: int,
        daily_drawdown_pct: float,
        daily_realized_pnl: float,
        daily_total_pnl: float,
        floating_pnl: float,
        equity: float,
        balance: float,
    ) -> None:
        """Keep the latest today snapshot's DD in sync when intra-day deposits/withdrawals occur."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, timestamp_utc, payload_json, daily_drawdown_pct FROM pnl_snapshots ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if row is None:
                return
            try:
                snap = PnLSnapshot.model_validate_json(row["payload_json"])
            except Exception:
                return
            if account_login is not None and snap.account_login is not None and int(snap.account_login) != int(account_login):
                return
            try:
                ts_dt = datetime.fromisoformat(str(snap.timestamp_utc).replace("Z", "+00:00"))
                if ts_dt.tzinfo is None:
                    ts_dt = ts_dt.replace(tzinfo=timezone.utc)
                snap_day = (ts_dt + timedelta(hours=tz_offset_hours)).strftime("%Y-%m-%d")
            except ValueError:
                return
            if snap_day != today_local:
                return
            if abs(float(snap.daily_drawdown_pct) - float(daily_drawdown_pct)) < 0.05:
                return
            updated = snap.model_copy(
                update={
                    "balance": round(float(balance), 2),
                    "equity": round(float(equity), 2),
                    "floating_pnl": round(float(floating_pnl), 2),
                    "daily_realized_pnl": round(float(daily_realized_pnl), 2),
                    "daily_total_pnl": round(float(daily_total_pnl), 2),
                    "daily_drawdown_pct": round(float(daily_drawdown_pct), 2),
                }
            )
            conn.execute(
                """
                UPDATE pnl_snapshots
                SET balance = ?, equity = ?, floating_pnl = ?,
                    daily_realized_pnl = ?, daily_total_pnl = ?,
                    daily_drawdown_pct = ?, payload_json = ?
                WHERE id = ?
                """,
                (
                    updated.balance,
                    updated.equity,
                    updated.floating_pnl,
                    updated.daily_realized_pnl,
                    updated.daily_total_pnl,
                    updated.daily_drawdown_pct,
                    updated.model_dump_json(),
                    int(row["id"]),
                ),
            )

    def save_skill_proposal(
        self, proposal_id: str, file_path: Path, proposal: SkillProposal
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO skill_proposals (
                    proposal_id, created_at_utc, status, diagnosis, hypothesis, file_path, payload_json
                ) VALUES (?, ?, 'PENDING', ?, ?, ?, ?)
                """,
                (
                    proposal_id,
                    now,
                    proposal.diagnosis,
                    proposal.hypothesis,
                    str(file_path),
                    proposal.model_dump_json(),
                ),
            )

    def get_proposal(self, proposal_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM skill_proposals WHERE proposal_id = ?", (proposal_id,)
            ).fetchone()
        if row is None:
            return None
        return dict(row)

    def mark_proposal_status(self, proposal_id: str, status: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE skill_proposals SET status = ? WHERE proposal_id = ?",
                (status, proposal_id),
            )

    def get_latest_pnl(self) -> Optional[PnLSnapshot]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM pnl_snapshots ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return PnLSnapshot.model_validate_json(row["payload_json"])

    def get_pnl_history(self, limit: int = 120) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT timestamp_utc, balance, equity, floating_pnl,
                       daily_realized_pnl, daily_total_pnl, daily_drawdown_pct
                FROM pnl_snapshots ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def list_skill_proposals(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM skill_proposals ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        results = []
        for r in rows:
            item = dict(r)
            item["payload"] = json.loads(item.pop("payload_json"))
            results.append(item)
        return results

    def is_bot_paused(self) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM bot_state WHERE key = 'bot_paused'"
            ).fetchone()
        return row is not None and row["value"].lower() == "true"

    def set_bot_paused(self, paused: bool) -> None:
        val = "true" if paused else "false"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO bot_state (key, value) VALUES ('bot_paused', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (val,),
            )

    def get_trading_mode(self, default: str = "AGGRESSIVE") -> str:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM bot_state WHERE key = 'trading_mode'"
            ).fetchone()
        if row is not None and str(row["value"]).upper() in {"AGGRESSIVE", "CONSERVATIVE"}:
            return str(row["value"]).upper()
        return default if default in {"AGGRESSIVE", "CONSERVATIVE"} else "AGGRESSIVE"

    def set_trading_mode(self, mode: str) -> str:
        normalized = mode.strip().upper()
        if normalized not in {"AGGRESSIVE", "CONSERVATIVE"}:
            raise ValueError(f"Mode tidak valid: {mode}. Pilih AGGRESSIVE atau CONSERVATIVE.")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO bot_state (key, value) VALUES ('trading_mode', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (normalized,),
            )
        return normalized

    def touch_scheduler_heartbeat(self) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO bot_state (key, value) VALUES ('scheduler_heartbeat', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (now,),
            )

    def get_scheduler_heartbeat(self) -> Optional[str]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM bot_state WHERE key = 'scheduler_heartbeat'"
            ).fetchone()
        return str(row["value"]) if row is not None else None

    def mark_poi_used(self, zone_id: str, bias: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO used_poi_zones (zone_id, bias, created_at_utc)
                VALUES (?, ?, ?)
                """,
                (zone_id, bias, now),
            )

    def get_used_poi_ids(self, limit: int = 300) -> set[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT zone_id FROM used_poi_zones ORDER BY created_at_utc DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return {str(r["zone_id"]) for r in rows}

    def record_scalp_open(
        self,
        *,
        ticket: int,
        zone_id: str,
        strategy_category: str = "smc",
        side: str,
        volume: float,
        entry_price: float,
        initial_sl: float,
        tp: float,
        opened_at_utc: Optional[str] = None,
    ) -> None:
        opened = opened_at_utc or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO scalp_trades (
                    ticket, zone_id, strategy_category, side, volume, entry_price, initial_sl, tp, opened_at_utc, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN')
                """,
                (ticket, zone_id, strategy_category, side, volume, entry_price, initial_sl, tp, opened),
            )

    def mark_scalp_be_locked(self, ticket: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE scalp_trades SET be_locked = 1 WHERE ticket = ?",
                (ticket,),
            )

    def update_scalp_max_profit_points(self, ticket: int, profit_points: float) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE scalp_trades
                SET max_profit_points = MAX(max_profit_points, ?)
                WHERE ticket = ?
                """,
                (profit_points, ticket),
            )

    def record_scalp_close(
        self,
        *,
        ticket: int,
        close_price: Optional[float],
        net_pnl: Optional[float],
        hold_seconds: float,
        exit_reason: str,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE scalp_trades
                SET status = 'CLOSED',
                    closed_at_utc = ?,
                    close_price = COALESCE(?, close_price),
                    net_pnl = COALESCE(?, net_pnl),
                    hold_seconds = ?,
                    exit_reason = ?
                WHERE ticket = ?
                """,
                (now, close_price, net_pnl, round(hold_seconds, 2), exit_reason, ticket),
            )

    def get_open_scalp_trades(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM scalp_trades WHERE status = 'OPEN'"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_last_scalp_close_time(self) -> Optional[datetime]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT closed_at_utc FROM scalp_trades
                WHERE status = 'CLOSED' AND closed_at_utc IS NOT NULL
                ORDER BY closed_at_utc DESC LIMIT 1
                """
            ).fetchone()
        if row is None or not row["closed_at_utc"]:
            return None
        return datetime.fromisoformat(str(row["closed_at_utc"]).replace("Z", "+00:00"))

    def save_smc_state(self, state: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO smc_state (key, payload_json, updated_at_utc) VALUES ('latest', ?, ?)
                ON CONFLICT(key) DO UPDATE SET payload_json = excluded.payload_json, updated_at_utc = excluded.updated_at_utc
                """,
                (json.dumps(state), now),
            )

    def get_smc_state(self) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json, updated_at_utc FROM smc_state WHERE key = 'latest'"
            ).fetchone()
        if row is None:
            return None
        data = json.loads(row["payload_json"])
        data["updated_at_utc"] = row["updated_at_utc"]
        return data

    def save_fsm_state(self, state: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO smc_state (key, payload_json, updated_at_utc) VALUES ('fsm_latest', ?, ?)
                ON CONFLICT(key) DO UPDATE SET payload_json = excluded.payload_json, updated_at_utc = excluded.updated_at_utc
                """,
                (json.dumps(state), now),
            )

    def get_fsm_state(self) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json, updated_at_utc FROM smc_state WHERE key = 'fsm_latest'"
            ).fetchone()
        if row is None:
            return None
        data = json.loads(row["payload_json"])
        data["updated_at_utc"] = row["updated_at_utc"]
        return data

    def get_effectiveness_metrics(self, limit: int = 20) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM scalp_trades ORDER BY opened_at_utc DESC"
            ).fetchall()
        all_rows = [dict(r) for r in rows]
        closed = [r for r in all_rows if r["status"] == "CLOSED"]
        open_rows = [r for r in all_rows if r["status"] == "OPEN"]

        pnls = [float(r["net_pnl"] or 0.0) for r in closed]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]
        be_count = sum(1 for r in closed if int(r.get("be_locked") or 0) == 1)
        holds = [float(r["hold_seconds"]) for r in closed if r.get("hold_seconds") is not None]

        gross_win = sum(wins)
        gross_loss = abs(sum(losses))
        profit_factor = (
            round(gross_win / gross_loss, 2)
            if gross_loss > 0
            else (99.99 if gross_win > 0 else 0.0)
        )
        win_rate = round((len(wins) / len(closed)) * 100.0, 1) if closed else 0.0
        be_rate = round((be_count / len(closed)) * 100.0, 1) if closed else 0.0
        net_pnl = round(sum(pnls), 2)
        expectancy = round(net_pnl / len(closed), 2) if closed else 0.0
        avg_hold = round(sum(holds) / len(holds), 1) if holds else 0.0

        breakdown: dict[str, int] = {}
        by_cat: dict[str, dict[str, Any]] = {}
        for r in closed:
            reason = str(r.get("exit_reason") or "OTHER")
            breakdown[reason] = breakdown.get(reason, 0) + 1
            cat = str(r.get("strategy_category") or "smc")
            bucket = by_cat.setdefault(
                cat, {"trades": 0, "wins": 0, "net_pnl": 0.0}
            )
            bucket["trades"] += 1
            pnl_v = float(r["net_pnl"] or 0.0)
            if pnl_v > 0:
                bucket["wins"] += 1
            bucket["net_pnl"] = round(bucket["net_pnl"] + pnl_v, 2)

        for bucket in by_cat.values():
            bucket["win_rate_pct"] = (
                round((bucket["wins"] / bucket["trades"]) * 100.0, 1)
                if bucket["trades"]
                else 0.0
            )

        return {
            "total_trades": len(all_rows),
            "open_count": len(open_rows),
            "closed_count": len(closed),
            "wins": len(wins),
            "losses": len(losses),
            "be_locked_count": be_count,
            "be_lock_rate_pct": be_rate,
            "win_rate_pct": win_rate,
            "profit_factor": profit_factor,
            "net_pnl_usd": net_pnl,
            "expectancy_usd": expectancy,
            "avg_hold_seconds": avg_hold,
            "exit_breakdown": breakdown,
            "by_category": by_cat,
            "recent_trades": all_rows[:limit],
        }

    def save_backtest_run(
        self, summary: dict[str, Any], trades: list[dict[str, Any]]
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO backtest_runs (
                    run_id, created_at_utc, mode, date_from_utc, date_to_utc,
                    currency, initial_equity, final_equity, net_pnl, total_trades,
                    wins, win_rate_pct, profit_factor, max_drawdown_pct, params_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(summary["run_id"]),
                    str(summary.get("created_at_utc") or now),
                    str(summary["mode"]),
                    str(summary["date_from_utc"]),
                    str(summary["date_to_utc"]),
                    str(summary.get("currency") or "USD"),
                    float(summary["initial_equity"]),
                    float(summary["final_equity"]),
                    float(summary["net_pnl"]),
                    int(summary["total_trades"]),
                    int(summary["wins"]),
                    float(summary["win_rate_pct"]),
                    float(summary["profit_factor"]),
                    float(summary["max_drawdown_pct"]),
                    json.dumps(summary.get("params") or {}),
                ),
            )
            conn.execute(
                "DELETE FROM backtest_trades WHERE run_id = ?",
                (str(summary["run_id"]),),
            )
            for t in trades:
                conn.execute(
                    """
                    INSERT INTO backtest_trades (
                        run_id, ticket, symbol, side, strategy_category,
                        volume, entry_price, close_price, net_pnl,
                        opened_at_utc, closed_at_utc, hold_seconds, exit_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(summary["run_id"]),
                        int(t["ticket"]),
                        str(t["symbol"]),
                        str(t["side"]),
                        str(t.get("strategy_category") or "backtest"),
                        float(t["volume"]),
                        float(t["entry_price"]),
                        float(t["close_price"]),
                        float(t["net_pnl"]),
                        str(t["opened_at_utc"]),
                        str(t["closed_at_utc"]),
                        float(t.get("hold_seconds") or 0.0),
                        str(t.get("exit_reason") or "BACKTEST"),
                    ),
                )

    def get_backtest_trades(self, days: int = 120) -> list[ClosedTradeRecord]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM backtest_trades
                WHERE closed_at_utc >= ?
                ORDER BY closed_at_utc DESC
                """,
                (cutoff,),
            ).fetchall()
        records: list[ClosedTradeRecord] = []
        for r in rows:
            cat = str(r["strategy_category"] or "backtest")
            reason = str(r["exit_reason"] or "BACKTEST")
            net_pnl = round(float(r["net_pnl"]), 2)
            records.append(
                ClosedTradeRecord(
                    ticket=int(r["ticket"]),
                    order_id=int(r["ticket"]),
                    symbol=str(r["symbol"]),
                    side=str(r["side"]),
                    volume=float(r["volume"]),
                    price=float(r["close_price"]),
                    profit=net_pnl,
                    swap=0.0,
                    commission=0.0,
                    net_pnl=net_pnl,
                    time_utc=str(r["closed_at_utc"]),
                    comment=f"[BACKTEST:{cat}] {reason}",
                )
            )
        return records

    def list_backtest_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM backtest_runs ORDER BY created_at_utc DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["params"] = json.loads(d.pop("params_json", "{}") or "{}")
            out.append(d)
        return out

    def clear_backtest_data(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM backtest_trades")
            deleted_trades = int(cur.rowcount or 0)
            conn.execute("DELETE FROM backtest_runs")
        return deleted_trades

    def update_agent_status(
        self,
        agent_id: str,
        status: str,
        current_task: str,
        last_output: str = "",
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO agent_status (agent_id, status, current_task, last_output, updated_at_utc)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(agent_id) DO UPDATE SET
                    status = excluded.status,
                    current_task = excluded.current_task,
                    last_output = CASE
                        WHEN excluded.last_output != '' THEN excluded.last_output
                        ELSE agent_status.last_output
                    END,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (agent_id, status.upper(), current_task, last_output, now),
            )

    def get_all_agent_statuses(self) -> dict[str, dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM agent_status").fetchall()
        return {str(r["agent_id"]): dict(r) for r in rows}

    def save_agent_message(
        self,
        agent_id: str,
        role: str,
        content: str,
        meta: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        meta_obj = meta or {}
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO agent_messages (agent_id, role, content, meta_json, created_at_utc)
                VALUES (?, ?, ?, ?, ?)
                """,
                (agent_id, role, content, json.dumps(meta_obj), now),
            )
            msg_id = int(cur.lastrowid or 0)
        return {
            "id": msg_id,
            "agent_id": agent_id,
            "role": role,
            "content": content,
            "meta": meta_obj,
            "created_at_utc": now,
        }

    def get_agent_messages(self, agent_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM agent_messages
                WHERE agent_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (agent_id, limit),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in reversed(rows):
            d = dict(r)
            d["meta"] = json.loads(d.pop("meta_json", "{}") or "{}")
            out.append(d)
        return out

    def clear_agent_messages(self, agent_id: str) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM agent_messages WHERE agent_id = ?", (agent_id,))
        return int(cur.rowcount or 0)

    def save_agent_lesson(self, lesson: dict[str, Any]) -> dict[str, Any]:
        now = str(lesson.get("created_at_utc") or datetime.now(timezone.utc).isoformat())
        tickets = lesson.get("source_tickets") or []
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO agent_lessons (
                    lesson_id, target_skill_id, pattern_type, title,
                    evidence_summary, rule_adjustment, auto_applied,
                    source_tickets_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(lesson["lesson_id"]),
                    str(lesson["target_skill_id"]),
                    str(lesson["pattern_type"]),
                    str(lesson["title"]),
                    str(lesson["evidence_summary"]),
                    str(lesson["rule_adjustment"]),
                    1 if lesson.get("auto_applied") else 0,
                    json.dumps(tickets),
                    now,
                ),
            )
        return {
            "lesson_id": str(lesson["lesson_id"]),
            "target_skill_id": str(lesson["target_skill_id"]),
            "pattern_type": str(lesson["pattern_type"]),
            "title": str(lesson["title"]),
            "evidence_summary": str(lesson["evidence_summary"]),
            "rule_adjustment": str(lesson["rule_adjustment"]),
            "auto_applied": bool(lesson.get("auto_applied")),
            "source_tickets": tickets,
            "created_at_utc": now,
        }

    def list_agent_lessons(
        self, skill_id: Optional[str] = None, limit: int = 30
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if skill_id:
                rows = conn.execute(
                    """
                    SELECT * FROM agent_lessons
                    WHERE target_skill_id = ?
                    ORDER BY created_at_utc DESC LIMIT ?
                    """,
                    (skill_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM agent_lessons
                    ORDER BY created_at_utc DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["auto_applied"] = bool(d.get("auto_applied"))
            d["source_tickets"] = json.loads(d.pop("source_tickets_json", "[]") or "[]")
            out.append(d)
        return out

    def get_skill_performance(
        self, tz_offset_hours: int = 7, now_utc: Optional[datetime] = None
    ) -> dict[str, dict[str, Any]]:
        """Compute daily, weekly, monthly & total winrate, trade counts, PnL, and backtest reference per skill."""
        tz = timezone(timedelta(hours=tz_offset_hours))
        today_local = (now_utc or datetime.now(timezone.utc)).astimezone(tz).date()
        week_start = today_local - timedelta(days=today_local.weekday())  # Monday

        with self._connect() as conn:
            scalp_rows = conn.execute(
                "SELECT * FROM scalp_trades WHERE status = 'CLOSED'"
            ).fetchall()
            bt_rows = conn.execute("SELECT * FROM backtest_trades").fetchall()

        perf: dict[str, dict[str, Any]] = {}

        def _bucket(cat_id: str) -> dict[str, Any]:
            return perf.setdefault(
                cat_id,
                {
                    "daily_trades": 0,
                    "daily_wins": 0,
                    "daily_losses": 0,
                    "daily_win_rate_pct": 0.0,
                    "daily_pnl": 0.0,
                    "weekly_trades": 0,
                    "weekly_wins": 0,
                    "weekly_losses": 0,
                    "weekly_win_rate_pct": 0.0,
                    "weekly_pnl": 0.0,
                    "monthly_trades": 0,
                    "monthly_wins": 0,
                    "monthly_losses": 0,
                    "monthly_win_rate_pct": 0.0,
                    "monthly_pnl": 0.0,
                    "total_trades": 0,
                    "total_wins": 0,
                    "total_losses": 0,
                    "total_win_rate_pct": 0.0,
                    "total_pnl": 0.0,
                    "sl_hits": 0,
                    "bt_trades": 0,
                    "bt_wins": 0,
                    "bt_win_rate_pct": 0.0,
                    "bt_pnl": 0.0,
                },
            )

        for r in scalp_rows:
            cat = str(r["strategy_category"] or "smc")
            b = _bucket(cat)
            pnl = float(r["net_pnl"] or 0.0)
            b["total_trades"] += 1
            if pnl > 0:
                b["total_wins"] += 1
            elif pnl < 0:
                b["total_losses"] += 1
            b["total_pnl"] = round(b["total_pnl"] + pnl, 2)
            if str(r["exit_reason"] or "").upper() == "SL_HIT":
                b["sl_hits"] += 1

            ts_raw = str(r["closed_at_utc"] or r["opened_at_utc"] or "")
            if ts_raw:
                try:
                    dt_loc = datetime.fromisoformat(ts_raw.replace("Z", "+00:00")).astimezone(tz)
                    d_loc = dt_loc.date()
                    if d_loc == today_local:
                        b["daily_trades"] += 1
                        if pnl > 0:
                            b["daily_wins"] += 1
                        elif pnl < 0:
                            b["daily_losses"] += 1
                        b["daily_pnl"] = round(b["daily_pnl"] + pnl, 2)
                    if d_loc >= week_start:
                        b["weekly_trades"] += 1
                        if pnl > 0:
                            b["weekly_wins"] += 1
                        elif pnl < 0:
                            b["weekly_losses"] += 1
                        b["weekly_pnl"] = round(b["weekly_pnl"] + pnl, 2)
                    if d_loc.year == today_local.year and d_loc.month == today_local.month:
                        b["monthly_trades"] += 1
                        if pnl > 0:
                            b["monthly_wins"] += 1
                        elif pnl < 0:
                            b["monthly_losses"] += 1
                        b["monthly_pnl"] = round(b["monthly_pnl"] + pnl, 2)
                except ValueError:
                    pass

        for r in bt_rows:
            cat = str(r["strategy_category"] or "smc")
            b = _bucket(cat)
            pnl = float(r["net_pnl"] or 0.0)
            b["bt_trades"] += 1
            if pnl > 0:
                b["bt_wins"] += 1
            b["bt_pnl"] = round(b["bt_pnl"] + pnl, 2)

        for b in perf.values():
            b["daily_win_rate_pct"] = (
                round((b["daily_wins"] / b["daily_trades"]) * 100.0, 1)
                if b["daily_trades"] > 0
                else 0.0
            )
            b["weekly_win_rate_pct"] = (
                round((b["weekly_wins"] / b["weekly_trades"]) * 100.0, 1)
                if b["weekly_trades"] > 0
                else 0.0
            )
            b["monthly_win_rate_pct"] = (
                round((b["monthly_wins"] / b["monthly_trades"]) * 100.0, 1)
                if b["monthly_trades"] > 0
                else 0.0
            )
            b["total_win_rate_pct"] = (
                round((b["total_wins"] / b["total_trades"]) * 100.0, 1)
                if b["total_trades"] > 0
                else 0.0
            )
            b["bt_win_rate_pct"] = (
                round((b["bt_wins"] / b["bt_trades"]) * 100.0, 1)
                if b["bt_trades"] > 0
                else 0.0
            )

        return perf

    @staticmethod
    def _sanitize_account_row(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        d = dict(row)
        pw = str(d.pop("password", "") or "")
        d["login"] = int(d["login"])
        d["demo_only"] = bool(d.get("demo_only", 1))
        d["is_active"] = bool(d.get("is_active", 0))
        d["is_cent"] = bool(d.get("is_cent", 0))
        d["currency"] = str(d.get("currency") or "").strip().upper()
        acct_mode = str(d.get("account_mode") or "").strip().upper()
        if acct_mode not in {"AUTO", "DEMO", "REAL"}:
            acct_mode = "AUTO"
        d["account_mode"] = acct_mode
        acct_type = str(d.get("account_type") or "").strip().upper()
        if acct_type not in {"DEMO", "REAL", "CONTEST"}:
            srv_lower = str(d.get("server") or "").lower()
            if ("live" in srv_lower or "real" in srv_lower) and "demo" not in srv_lower:
                acct_type = "REAL"
            else:
                acct_type = "DEMO" if d["demo_only"] else "REAL"
        d["account_type"] = acct_type
        d["has_password"] = bool(pw)
        return d

    def get_mt5_account_epoch(self) -> str:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM bot_state WHERE key = 'mt5_account_epoch'"
            ).fetchone()
        return str(row["value"]) if row is not None else "0"

    def _bump_mt5_account_epoch(self, conn: sqlite3.Connection) -> str:
        cur_row = conn.execute(
            "SELECT value FROM bot_state WHERE key = 'mt5_account_epoch'"
        ).fetchone()
        next_epoch = str(int(cur_row["value"]) + 1) if cur_row is not None and str(cur_row["value"]).isdigit() else "1"
        conn.execute(
            """
            INSERT INTO bot_state (key, value) VALUES ('mt5_account_epoch', ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (next_epoch,),
        )
        return next_epoch

    def ensure_default_mt5_account(self, settings: Any) -> None:
        """Seed saved MT5 account list from .env once if table is currently empty."""
        if getattr(settings, "mt5_login", None) is None or not getattr(settings, "mt5_server", ""):
            return
        with self._connect() as conn:
            count_row = conn.execute("SELECT COUNT(*) AS cnt FROM mt5_accounts").fetchone()
            if int(count_row["cnt"]) > 0:
                return
            now = datetime.now(timezone.utc).isoformat()
            login = int(settings.mt5_login)
            conn.execute(
                """
                INSERT INTO mt5_accounts (
                    account_id, label, login, password, server, symbol,
                    demo_only, is_active, created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    f"acc_{login}",
                    f"Default ({login})",
                    login,
                    str(getattr(settings, "mt5_password", "") or ""),
                    str(settings.mt5_server),
                    str(getattr(settings, "mt5_symbol", "XAUUSD") or "XAUUSD"),
                    1 if getattr(settings, "demo_only", True) else 0,
                    now,
                    now,
                ),
            )
            self._bump_mt5_account_epoch(conn)

    def list_mt5_accounts(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM mt5_accounts ORDER BY is_active DESC, updated_at_utc DESC"
            ).fetchall()
        return [self._sanitize_account_row(r) for r in rows]

    def get_mt5_account(self, account_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM mt5_accounts WHERE account_id = ?",
                (account_id,),
            ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["login"] = int(d["login"])
        d["demo_only"] = bool(d.get("demo_only", 1))
        d["is_active"] = bool(d.get("is_active", 0))
        return d

    def get_active_mt5_account(self) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM mt5_accounts WHERE is_active = 1 LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["login"] = int(d["login"])
        d["demo_only"] = bool(d.get("demo_only", 1))
        d["is_active"] = True
        return d

    def upsert_mt5_account(
        self,
        *,
        label: str,
        login: int,
        password: str,
        server: str,
        symbol: str = "XAUUSD",
        demo_only: bool = True,
        account_mode: Optional[str] = None,
        account_type: Optional[str] = None,
        currency: Optional[str] = None,
        is_cent: Optional[bool] = None,
        account_id: Optional[str] = None,
        activate: bool = False,
    ) -> dict[str, Any]:
        clean_label = label.strip() or f"Akun {login}"
        clean_server = server.strip()
        clean_symbol = symbol.strip() or "XAUUSD"
        if clean_symbol.startswith("#") or "GOLDMAN" in clean_symbol.upper():
            clean_symbol = "XAUUSD"
        if not clean_server:
            raise ValueError("Server broker tidak boleh kosong.")
        aid = (account_id or "").strip() or f"acc_{int(login)}_{clean_server.lower().replace(' ', '_')[:24]}"
        now = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT password, created_at_utc, is_active, account_mode, account_type, currency, is_cent FROM mt5_accounts WHERE account_id = ?",
                (aid,),
            ).fetchone()
            final_pw = password if password else (str(existing["password"]) if existing is not None else "")
            if not final_pw:
                raise ValueError("Password MT5 wajib diisi untuk akun baru.")
            created = str(existing["created_at_utc"]) if existing is not None else now
            keep_active = bool(existing["is_active"]) if existing is not None else False
            will_activate = activate or keep_active
            final_mode = (
                account_mode.strip().upper()
                if account_mode
                else (
                    str(existing["account_mode"] or "AUTO").upper()
                    if existing is not None
                    else ("DEMO" if demo_only else "REAL")
                )
            )
            if final_mode not in {"AUTO", "DEMO", "REAL"}:
                final_mode = "AUTO"
            srv_lower = clean_server.lower()
            inferred_real = ("live" in srv_lower or "real" in srv_lower) and "demo" not in srv_lower
            final_type = (
                account_type.strip().upper()
                if account_type
                else ("REAL" if (final_mode == "REAL" or (final_mode == "AUTO" and inferred_real)) else ("DEMO" if demo_only else "REAL"))
            )
            final_curr = (
                currency.strip().upper()
                if currency is not None
                else (str(existing["currency"] or "") if existing is not None else "")
            )
            final_cent = (
                (1 if is_cent else 0)
                if is_cent is not None
                else (int(existing["is_cent"] or 0) if existing is not None else 0)
            )
            if activate:
                conn.execute("UPDATE mt5_accounts SET is_active = 0")
            conn.execute(
                """
                INSERT INTO mt5_accounts (
                    account_id, label, login, password, server, symbol,
                    demo_only, account_mode, account_type, currency, is_cent,
                    is_active, created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id) DO UPDATE SET
                    label = excluded.label,
                    login = excluded.login,
                    password = excluded.password,
                    server = excluded.server,
                    symbol = excluded.symbol,
                    demo_only = excluded.demo_only,
                    account_mode = excluded.account_mode,
                    account_type = excluded.account_type,
                    currency = excluded.currency,
                    is_cent = excluded.is_cent,
                    is_active = excluded.is_active,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    aid,
                    clean_label,
                    int(login),
                    final_pw,
                    clean_server,
                    clean_symbol,
                    1 if (final_mode == "DEMO" or (final_mode != "AUTO" and demo_only)) else 0,
                    final_mode,
                    final_type,
                    final_curr,
                    final_cent,
                    1 if will_activate else 0,
                    created,
                    now,
                ),
            )
            if will_activate:
                self._bump_mt5_account_epoch(conn)
            row = conn.execute(
                "SELECT * FROM mt5_accounts WHERE account_id = ?", (aid,)
            ).fetchone()
        return self._sanitize_account_row(row)

    def sync_mt5_account_metadata(
        self,
        account_id: str,
        *,
        is_demo: bool,
        account_type: str,
        currency: str,
        is_cent: bool,
        symbol: Optional[str] = None,
        update_demo_only: bool = False,
    ) -> Optional[dict[str, Any]]:
        now = datetime.now(timezone.utc).isoformat()
        clean_type = (account_type or ("DEMO" if is_demo else "REAL")).strip().upper()
        clean_curr = (currency or "").strip().upper()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM mt5_accounts WHERE account_id = ?", (account_id,)
            ).fetchone()
            if row is None:
                return None
            new_demo = (1 if is_demo else 0) if update_demo_only else int(row["demo_only"])
            cur_mode = str(row["account_mode"] or "AUTO").upper()
            new_mode = "AUTO" if update_demo_only else cur_mode
            new_sym = symbol.strip() if symbol else str(row["symbol"])
            if not new_sym or new_sym.startswith("#") or "GOLDMAN" in new_sym.upper():
                new_sym = "XAUUSD"
            changed = (
                int(row["demo_only"]) != new_demo
                or cur_mode != new_mode
                or str(row["account_type"] or "").upper() != clean_type
                or str(row["currency"] or "").upper() != clean_curr
                or int(row["is_cent"] or 0) != (1 if is_cent else 0)
                or str(row["symbol"] or "") != new_sym
            )
            if changed:
                conn.execute(
                    """
                    UPDATE mt5_accounts
                    SET demo_only = ?, account_mode = ?, account_type = ?, currency = ?, is_cent = ?, symbol = ?, updated_at_utc = ?
                    WHERE account_id = ?
                    """,
                    (new_demo, new_mode, clean_type, clean_curr, 1 if is_cent else 0, new_sym, now, account_id),
                )
                if (update_demo_only and int(row["demo_only"]) != new_demo) or cur_mode != new_mode:
                    self._bump_mt5_account_epoch(conn)
            updated = conn.execute(
                "SELECT * FROM mt5_accounts WHERE account_id = ?", (account_id,)
            ).fetchone()
        return self._sanitize_account_row(updated) if updated is not None else None

    def activate_mt5_account(self, account_id: str) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM mt5_accounts WHERE account_id = ?", (account_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Akun '{account_id}' tidak ditemukan.")
            conn.execute("UPDATE mt5_accounts SET is_active = 0")
            conn.execute(
                "UPDATE mt5_accounts SET is_active = 1, updated_at_utc = ? WHERE account_id = ?",
                (now, account_id),
            )
            self._bump_mt5_account_epoch(conn)
            updated = conn.execute(
                "SELECT * FROM mt5_accounts WHERE account_id = ?", (account_id,)
            ).fetchone()
        return self._sanitize_account_row(updated)

    def delete_mt5_account(self, account_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT is_active FROM mt5_accounts WHERE account_id = ?", (account_id,)
            ).fetchone()
            if row is None:
                return False
            if bool(row["is_active"]):
                raise ValueError("Akun yang sedang aktif tidak boleh dihapus. Switch ke akun lain dulu.")
            cur = conn.execute("DELETE FROM mt5_accounts WHERE account_id = ?", (account_id,))
        return int(cur.rowcount or 0) > 0

    def get_llm_epoch(self) -> str:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM bot_state WHERE key = 'llm_settings_epoch'"
            ).fetchone()
        return str(row["value"]) if row is not None else "0"

    def get_llm_settings(self) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM bot_state WHERE key = 'llm_settings'"
            ).fetchone()
        if row is None:
            return None
        try:
            data = json.loads(str(row["value"]))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    @staticmethod
    def mask_api_key(key: str) -> str:
        clean = (key or "").strip()
        if not clean or clean == "your_gemini_api_key_here":
            return ""
        if len(clean) <= 8:
            return "••••" + clean[-2:]
        return f"{clean[:4]}••••{clean[-4:]}"

    def save_llm_settings(
        self,
        *,
        provider: str,
        base_url: str,
        api_key: str,
        analyst_model: str,
        news_model: str,
        brain_model: str,
        fallback_model: str,
    ) -> dict[str, Any]:
        with self._connect() as conn:
            existing_row = conn.execute(
                "SELECT value FROM bot_state WHERE key = 'llm_settings'"
            ).fetchone()
            existing: dict[str, Any] = {}
            if existing_row is not None:
                try:
                    existing = json.loads(str(existing_row["value"])) or {}
                except Exception:
                    existing = {}

            final_key = api_key.strip() if api_key.strip() else str(existing.get("api_key") or "").strip()
            payload = {
                "provider": (provider or "auto").strip().lower(),
                "base_url": (base_url or "").strip(),
                "api_key": final_key,
                "analyst_model": analyst_model.strip(),
                "news_model": news_model.strip(),
                "brain_model": brain_model.strip(),
                "fallback_model": fallback_model.strip(),
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            cur_epoch_row = conn.execute(
                "SELECT value FROM bot_state WHERE key = 'llm_settings_epoch'"
            ).fetchone()
            next_epoch = (
                str(int(cur_epoch_row["value"]) + 1)
                if cur_epoch_row is not None and str(cur_epoch_row["value"]).isdigit()
                else "1"
            )
            conn.execute(
                """
                INSERT INTO bot_state (key, value) VALUES ('llm_settings', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (json.dumps(payload),),
            )
            conn.execute(
                """
                INSERT INTO bot_state (key, value) VALUES ('llm_settings_epoch', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (next_epoch,),
            )
        return payload


    # ------------------------------------------------------------------
    # Master Agent (CEO) persistence
    # ------------------------------------------------------------------
    def get_master_settings_raw(self) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM bot_state WHERE key = 'master_agent_settings'"
            ).fetchone()
        if row is None:
            return None
        try:
            data = json.loads(str(row["value"]))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def save_master_settings_raw(self, payload: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO bot_state (key, value) VALUES ('master_agent_settings', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (json.dumps(payload),),
            )

    def append_master_decision(self, decision: dict[str, Any], keep: int = 40) -> None:
        """Persist the latest Master Agent decisions as a capped ring buffer (newest first)."""
        item = dict(decision)
        item.setdefault("timestamp_utc", datetime.now(timezone.utc).isoformat())
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM bot_state WHERE key = 'master_agent_decisions'"
            ).fetchone()
            items: list[dict[str, Any]] = []
            if row is not None:
                try:
                    loaded = json.loads(str(row["value"]))
                    if isinstance(loaded, list):
                        items = loaded
                except Exception:
                    items = []
            items.insert(0, item)
            items = items[: max(1, keep)]
            conn.execute(
                """
                INSERT INTO bot_state (key, value) VALUES ('master_agent_decisions', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (json.dumps(items),),
            )

    def get_master_decisions(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM bot_state WHERE key = 'master_agent_decisions'"
            ).fetchone()
        if row is None:
            return []
        try:
            loaded = json.loads(str(row["value"]))
            return loaded[: max(1, limit)] if isinstance(loaded, list) else []
        except Exception:
            return []

    def get_recent_scalp_pnls(self, limit: int = 10) -> list[float]:
        """Net PnL of the most recently closed scalp trades (newest first)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT net_pnl FROM scalp_trades
                WHERE status = 'CLOSED' AND net_pnl IS NOT NULL AND closed_at_utc IS NOT NULL
                ORDER BY closed_at_utc DESC LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
        return [float(r["net_pnl"]) for r in rows]


    # ------------------------------------------------------------------
    # Dynamic Drawdown & Risk Guardrails persistence
    # ------------------------------------------------------------------
    def get_guardrails_epoch(self) -> str:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM bot_state WHERE key = 'guardrails_epoch'"
            ).fetchone()
        return str(row["value"]) if row is not None else "0"

    def get_guardrails_settings(self) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM bot_state WHERE key = 'guardrails_settings'"
            ).fetchone()
        if row is None:
            return None
        try:
            data = json.loads(str(row["value"]))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def save_guardrails_settings(self, overrides: dict[str, Any]) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM bot_state WHERE key = 'guardrails_settings'"
            ).fetchone()
            existing: dict[str, Any] = {}
            if row is not None:
                try:
                    existing = json.loads(str(row["value"])) or {}
                except Exception:
                    existing = {}
            merged = {**existing, **overrides, "updated_at_utc": datetime.now(timezone.utc).isoformat()}
            cur_epoch_row = conn.execute(
                "SELECT value FROM bot_state WHERE key = 'guardrails_epoch'"
            ).fetchone()
            next_epoch = (
                str(int(cur_epoch_row["value"]) + 1)
                if cur_epoch_row is not None and str(cur_epoch_row["value"]).isdigit()
                else "1"
            )
            conn.execute(
                """
                INSERT INTO bot_state (key, value) VALUES ('guardrails_settings', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (json.dumps(merged),),
            )
            conn.execute(
                """
                INSERT INTO bot_state (key, value) VALUES ('guardrails_epoch', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (next_epoch,),
            )
        return merged

    def reset_guardrails_settings(self) -> None:
        with self._connect() as conn:
            cur_epoch_row = conn.execute(
                "SELECT value FROM bot_state WHERE key = 'guardrails_epoch'"
            ).fetchone()
            next_epoch = (
                str(int(cur_epoch_row["value"]) + 1)
                if cur_epoch_row is not None and str(cur_epoch_row["value"]).isdigit()
                else "1"
            )
            conn.execute("DELETE FROM bot_state WHERE key = 'guardrails_settings'")
            conn.execute(
                """
                INSERT INTO bot_state (key, value) VALUES ('guardrails_epoch', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (next_epoch,),
            )


    # ------------------------------------------------------------------
    # Generic JSON state helpers
    # ------------------------------------------------------------------
    def get_json_state(self, key: str) -> Any:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM bot_state WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        try:
            return json.loads(str(row["value"]))
        except Exception:
            return None

    def set_json_state(self, key: str, value: Any) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO bot_state (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, json.dumps(value)),
            )

    # ------------------------------------------------------------------
    # LLM token usage & cost ledger
    # ------------------------------------------------------------------
    def record_llm_usage(
        self,
        *,
        agent_id: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        purpose: str = "",
        estimated: bool = False,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO llm_usage (created_at_utc, agent_id, purpose, model, input_tokens,
                                       output_tokens, cost_usd, estimated)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    agent_id or "unknown",
                    purpose or "",
                    model or "",
                    int(max(0, input_tokens)),
                    int(max(0, output_tokens)),
                    float(max(0.0, cost_usd)),
                    1 if estimated else 0,
                ),
            )

    def get_llm_usage_summary(self, since_utc_iso: str) -> dict[str, Any]:
        """Aggregate token usage & cost since a UTC timestamp, total and per agent."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT agent_id, COUNT(*) AS calls, SUM(input_tokens) AS tin,
                       SUM(output_tokens) AS tout, SUM(cost_usd) AS cost
                FROM llm_usage WHERE created_at_utc >= ?
                GROUP BY agent_id
                """,
                (since_utc_iso,),
            ).fetchall()
        per_agent: dict[str, dict[str, Any]] = {}
        total = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
        for r in rows:
            item = {
                "calls": int(r["calls"] or 0),
                "input_tokens": int(r["tin"] or 0),
                "output_tokens": int(r["tout"] or 0),
                "cost_usd": round(float(r["cost"] or 0.0), 6),
            }
            per_agent[str(r["agent_id"])] = item
            for k in ("calls", "input_tokens", "output_tokens"):
                total[k] += item[k]
            total["cost_usd"] += item["cost_usd"]
        total["cost_usd"] = round(total["cost_usd"], 6)
        return {"since_utc": since_utc_iso, "total": total, "per_agent": per_agent}

    # ------------------------------------------------------------------
    # Agent reports (job feed per agent + Master Agent meeting minutes)
    # ------------------------------------------------------------------
    def save_agent_report(
        self,
        *,
        agent_id: str,
        kind: str = "REPORT",
        stance: str = "NEUTRAL",
        conviction: float = 0.0,
        veto: bool = False,
        headline: str = "",
        payload: Optional[dict[str, Any]] = None,
        cost_usd: float = 0.0,
        meeting_id: str = "",
        keep_per_agent: int = 400,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO agent_reports (created_at_utc, agent_id, kind, stance, conviction, veto,
                                           headline, payload_json, cost_usd, meeting_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    agent_id,
                    kind,
                    stance,
                    float(conviction),
                    1 if veto else 0,
                    headline[:500],
                    json.dumps(payload or {}, default=str),
                    float(cost_usd),
                    meeting_id,
                ),
            )
            new_id = int(cur.lastrowid or 0)
            conn.execute(
                """
                DELETE FROM agent_reports WHERE agent_id = ? AND id NOT IN (
                    SELECT id FROM agent_reports WHERE agent_id = ? ORDER BY id DESC LIMIT ?
                )
                """,
                (agent_id, agent_id, max(20, keep_per_agent)),
            )
        return new_id

    def get_agent_reports(
        self,
        agent_id: Optional[str] = None,
        limit: int = 50,
        meeting_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM agent_reports"
        clauses: list[str] = []
        params: list[Any] = []
        if agent_id:
            clauses.append("agent_id = ?")
            params.append(agent_id)
        if meeting_id:
            clauses.append("meeting_id = ?")
            params.append(meeting_id)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, min(500, limit)))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            try:
                d["payload"] = json.loads(d.pop("payload_json") or "{}")
            except Exception:
                d["payload"] = {}
            d["veto"] = bool(d.get("veto"))
            out.append(d)
        return out

    # ── Economic High-Impact News Events (NFP / FOMC / CPI / etc.) ────

    def upsert_news_events(self, events: list[dict[str, Any]]) -> int:
        """Upsert USD economic news events while preserving manual edits and non-empty actual/notes."""
        if not events:
            return 0
        now_iso = datetime.now(timezone.utc).isoformat()
        count = 0
        with self._connect() as conn:
            for raw in events:
                if not isinstance(raw, dict):
                    continue
                title = str(raw.get("title") or "").strip()
                raw_time = str(raw.get("event_time_utc") or "").strip()
                if not title or not raw_time:
                    continue
                try:
                    dt = datetime.fromisoformat(raw_time.replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    else:
                        dt = dt.astimezone(timezone.utc)
                    event_time_utc = dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
                except ValueError:
                    continue

                category = str(raw.get("category") or "OTHER_HIGH").strip().upper() or "OTHER_HIGH"
                country = str(raw.get("country") or "USD").strip().upper() or "USD"
                impact = str(raw.get("impact") or "High").strip() or "High"
                previous = str(raw.get("previous") or "").strip()
                consensus = str(raw.get("consensus") or raw.get("forecast") or "").strip()
                actual = str(raw.get("actual") or "").strip()
                notes = str(raw.get("notes") or "").strip()
                source = str(raw.get("source") or "feed").strip().lower()
                if source not in ("feed", "manual"):
                    source = "feed"

                event_id = str(raw.get("event_id") or "").strip()
                if not event_id:
                    slug = hashlib.sha1(title.lower().encode("utf-8")).hexdigest()[:8]
                    event_id = f"{event_time_utc[:16]}_{category}_{slug}"

                existing = conn.execute(
                    "SELECT * FROM economic_news_events WHERE event_id = ?",
                    (event_id,),
                ).fetchone()

                if existing is not None and source != "manual":
                    ex = dict(existing)
                    if ex.get("source") == "manual":
                        # Never overwrite manual edits from feed, only fill empty actual/prev/cons
                        title = ex["title"] or title
                        category = ex["category"] or category
                        impact = ex["impact"] or impact
                        previous = ex["previous"] or previous
                        consensus = ex["consensus"] or consensus
                        actual = ex["actual"] or actual
                        notes = ex["notes"] or notes
                        source = "manual"
                    else:
                        previous = previous or str(ex.get("previous") or "")
                        consensus = consensus or str(ex.get("consensus") or "")
                        actual = actual or str(ex.get("actual") or "")
                        notes = notes or str(ex.get("notes") or "")

                conn.execute(
                    """
                    INSERT INTO economic_news_events (
                        event_id, event_time_utc, category, title, country, impact,
                        previous, consensus, actual, notes, source, updated_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(event_id) DO UPDATE SET
                        event_time_utc = excluded.event_time_utc,
                        category = excluded.category,
                        title = excluded.title,
                        country = excluded.country,
                        impact = excluded.impact,
                        previous = excluded.previous,
                        consensus = excluded.consensus,
                        actual = excluded.actual,
                        notes = excluded.notes,
                        source = excluded.source,
                        updated_at_utc = excluded.updated_at_utc
                    """,
                    (
                        event_id,
                        event_time_utc,
                        category,
                        title,
                        country,
                        impact,
                        previous,
                        consensus,
                        actual,
                        notes,
                        source,
                        now_iso,
                    ),
                )
                count += 1
        return count

    def list_news_events(
        self,
        *,
        start_utc: Optional[str] = None,
        end_utc: Optional[str] = None,
        category: Optional[str] = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM economic_news_events"
        clauses: list[str] = []
        params: list[Any] = []
        if start_utc:
            clauses.append("event_time_utc >= ?")
            params.append(start_utc)
        if end_utc:
            clauses.append("event_time_utc <= ?")
            params.append(end_utc)
        if category and category.upper() != "ALL":
            clauses.append("category = ?")
            params.append(category.upper())
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY event_time_utc DESC LIMIT ?"
        params.append(max(1, min(2000, limit)))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def delete_news_event(self, event_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM economic_news_events WHERE event_id = ?",
                (event_id.strip(),),
            )
            return cur.rowcount > 0

    # ---- Trade Journaling (Auto-Synced Agent & Manual + Trader Edits) ----

    def get_scalp_trades_map(self, limit: int = 500) -> dict[int, dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM scalp_trades ORDER BY opened_at_utc DESC LIMIT ?",
                (max(1, min(2000, limit)),),
            ).fetchall()
        return {int(r["ticket"]): dict(r) for r in rows if r["ticket"] is not None}

    def get_journal_entry(self, journal_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM trade_journals WHERE journal_id = ?",
                (journal_id.strip(),),
            ).fetchone()
        return dict(row) if row is not None else None

    def get_journal_by_ticket(self, ticket: int) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM trade_journals WHERE ticket = ? ORDER BY updated_at_utc DESC LIMIT 1",
                (int(ticket),),
            ).fetchone()
        return dict(row) if row is not None else None

    def upsert_auto_journal_entry(self, entry: dict[str, Any]) -> dict[str, Any]:
        """Auto-create or update a trade journal row from Agent/MT5 execution while preserving user manual edits."""
        from journal import (
            classify_actual_outcome,
            classify_market_session,
            compute_rr_metrics,
            parse_utc_iso,
        )

        now_iso = datetime.now(timezone.utc).isoformat()
        ticket_raw = entry.get("ticket")
        ticket = int(ticket_raw) if ticket_raw not in (None, "", 0) else None
        journal_id = str(entry.get("journal_id") or (f"MT5_{ticket}" if ticket else f"AUTO_{int(datetime.now(timezone.utc).timestamp())}")).strip()

        existing = self.get_journal_entry(journal_id)
        if existing is None and ticket is not None:
            existing = self.get_journal_by_ticket(ticket)
            if existing is not None:
                journal_id = str(existing["journal_id"])

        ex = existing or {}
        user_edited = int(ex.get("user_edited") or 0) == 1

        symbol = str(entry.get("symbol") or ex.get("symbol") or "XAUUSD").strip()
        side = str(entry.get("side") or ex.get("side") or "BUY").strip().upper()
        if side not in ("BUY", "SELL"):
            side = "BUY"
        source = str(entry.get("source") or ex.get("source") or "MANUAL").strip().upper()
        if source not in ("AGENT", "MANUAL"):
            source = "MANUAL"
        # Prefer AGENT if either existing or incoming confirmed AGENT (unless user manually switched source)
        if not user_edited and str(ex.get("source") or "").upper() == "AGENT":
            source = "AGENT"

        incoming_status = str(entry.get("status") or ex.get("status") or "OPEN").strip().upper()
        # Never downgrade a CLOSED trade back to OPEN
        status = "CLOSED" if (str(ex.get("status") or "").upper() == "CLOSED" or incoming_status == "CLOSED") else "OPEN"

        def _fval(key: str, prefer_incoming: bool = True) -> Optional[float]:
            v_in = entry.get(key)
            v_ex = ex.get(key)
            if prefer_incoming:
                if v_in is not None and float(v_in) != 0.0:
                    return float(v_in)
                if v_ex is not None and float(v_ex) != 0.0:
                    return float(v_ex)
                return float(v_in) if v_in is not None else (float(v_ex) if v_ex is not None else None)
            if v_ex is not None and float(v_ex) != 0.0:
                return float(v_ex)
            return float(v_in) if v_in is not None else None

        volume = float(entry.get("volume") or ex.get("volume") or 0.0)
        entry_price = _fval("entry_price", prefer_incoming=not user_edited)
        close_price = _fval("close_price", prefer_incoming=True) if status == "CLOSED" else _fval("close_price", prefer_incoming=True)
        sl_price = _fval("sl_price", prefer_incoming=not user_edited)
        tp_price = _fval("tp_price", prefer_incoming=not user_edited)
        net_pnl = float(entry["net_pnl"]) if entry.get("net_pnl") is not None else (float(ex["net_pnl"]) if ex.get("net_pnl") is not None else None)

        opened_at_utc = str(entry.get("opened_at_utc") or ex.get("opened_at_utc") or now_iso)
        closed_at_utc = str(entry.get("closed_at_utc") or ex.get("closed_at_utc") or "") or None
        if status == "CLOSED" and not closed_at_utc:
            closed_at_utc = now_iso

        duration_seconds: Optional[float] = None
        if entry.get("duration_seconds") is not None and float(entry["duration_seconds"]) >= 0:
            duration_seconds = round(float(entry["duration_seconds"]), 1)
        elif ex.get("duration_seconds") is not None and status == "CLOSED":
            duration_seconds = round(float(ex["duration_seconds"]), 1)
        else:
            dt_o = parse_utc_iso(opened_at_utc)
            dt_c = parse_utc_iso(closed_at_utc) if closed_at_utc else None
            if dt_o and dt_c and dt_c >= dt_o:
                duration_seconds = round((dt_c - dt_o).total_seconds(), 1)

        in_outcome = str(entry.get("actual_outcome") or "").strip().upper()
        ex_outcome = str(ex.get("actual_outcome") or "").strip().upper()
        if user_edited and ex_outcome and ex_outcome != "OPEN" and status == "CLOSED":
            actual_outcome = ex_outcome
        elif in_outcome in ("OPEN", "TP", "SL+", "BE", "SL", "MANUAL"):
            actual_outcome = in_outcome
        else:
            actual_outcome = classify_actual_outcome(
                status=status,
                side=side,
                entry_price=entry_price,
                close_price=close_price,
                sl_price=sl_price,
                tp_price=tp_price,
                net_pnl=net_pnl,
                exit_reason=entry.get("exit_reason"),
                close_reason_code=entry.get("close_reason_code"),
                comment=str(entry.get("comment") or ex.get("comment") or ""),
                be_locked=bool(entry.get("be_locked")),
            )

        rr_planned, rr_realized = compute_rr_metrics(
            side=side,
            entry_price=entry_price,
            sl_price=sl_price,
            tp_price=tp_price,
            close_price=close_price if status == "CLOSED" else None,
        )

        # Context & Notes: preserve user-edited or already-populated context!
        market_session = (
            str(ex.get("market_session") or "").strip()
            if (user_edited and str(ex.get("market_session") or "").strip())
            else (str(entry.get("market_session") or ex.get("market_session") or "").strip() or classify_market_session(opened_at_utc))
        )
        market_bias = (
            str(ex.get("market_bias") or "").strip()
            if (user_edited or str(ex.get("market_bias") or "").strip())
            else str(entry.get("market_bias") or "").strip()
        )
        news_condition = (
            str(ex.get("news_condition") or "").strip()
            if (user_edited or str(ex.get("news_condition") or "").strip())
            else str(entry.get("news_condition") or "").strip()
        )
        setup_name = (
            str(ex.get("setup_name") or "").strip()
            if (user_edited and str(ex.get("setup_name") or "").strip())
            else (str(entry.get("setup_name") or "").strip() or str(ex.get("setup_name") or "").strip())
        )
        # Never overwrite an existing non-empty entry_reason or exit_notes!
        entry_reason = str(ex.get("entry_reason") or "").strip() or str(entry.get("entry_reason") or "").strip()
        exit_notes = str(ex.get("exit_notes") or "").strip() or str(entry.get("exit_notes") or "").strip()
        emotion_tag = str(ex.get("emotion_tag") or "").strip() or str(entry.get("emotion_tag") or "").strip()
        rating = int(ex.get("rating") or entry.get("rating") or 0)
        comment = str(entry.get("comment") or ex.get("comment") or "").strip()
        created_at = str(ex.get("created_at_utc") or now_iso)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO trade_journals (
                    journal_id, ticket, symbol, side, source, status, volume,
                    entry_price, close_price, sl_price, tp_price, actual_outcome,
                    net_pnl, rr_planned, rr_realized,
                    opened_at_utc, closed_at_utc, duration_seconds,
                    market_bias, news_condition, market_session,
                    setup_name, entry_reason, exit_notes, emotion_tag, rating,
                    comment, user_edited, created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(journal_id) DO UPDATE SET
                    ticket = COALESCE(excluded.ticket, trade_journals.ticket),
                    symbol = excluded.symbol,
                    side = excluded.side,
                    source = excluded.source,
                    status = excluded.status,
                    volume = excluded.volume,
                    entry_price = excluded.entry_price,
                    close_price = excluded.close_price,
                    sl_price = excluded.sl_price,
                    tp_price = excluded.tp_price,
                    actual_outcome = excluded.actual_outcome,
                    net_pnl = excluded.net_pnl,
                    rr_planned = excluded.rr_planned,
                    rr_realized = excluded.rr_realized,
                    opened_at_utc = excluded.opened_at_utc,
                    closed_at_utc = excluded.closed_at_utc,
                    duration_seconds = excluded.duration_seconds,
                    market_bias = excluded.market_bias,
                    news_condition = excluded.news_condition,
                    market_session = excluded.market_session,
                    setup_name = excluded.setup_name,
                    entry_reason = excluded.entry_reason,
                    exit_notes = excluded.exit_notes,
                    emotion_tag = excluded.emotion_tag,
                    rating = excluded.rating,
                    comment = excluded.comment,
                    user_edited = excluded.user_edited,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    journal_id, ticket, symbol, side, source, status, volume,
                    entry_price, close_price, sl_price, tp_price, actual_outcome,
                    net_pnl, rr_planned, rr_realized,
                    opened_at_utc, closed_at_utc, duration_seconds,
                    market_bias, news_condition, market_session,
                    setup_name, entry_reason, exit_notes, emotion_tag, rating,
                    comment, 1 if user_edited else 0, created_at, now_iso,
                ),
            )
        return self.get_journal_entry(journal_id) or {}

    def create_manual_journal_entry(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Create a brand-new manual trade journal entry initiated directly by the trader."""
        from journal import classify_market_session, compute_rr_metrics, parse_utc_iso

        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        ticket_raw = payload.get("ticket")
        ticket = int(ticket_raw) if ticket_raw not in (None, "", 0) else None
        jid = str(payload.get("journal_id") or f"MANUAL_{int(now_dt.timestamp() * 1000)}").strip()
        symbol = str(payload.get("symbol") or "XAUUSD").strip().upper()
        side = str(payload.get("side") or "BUY").strip().upper()
        if side not in ("BUY", "SELL"):
            side = "BUY"
        source = str(payload.get("source") or "MANUAL").strip().upper()
        if source not in ("AGENT", "MANUAL"):
            source = "MANUAL"
        status = str(payload.get("status") or "CLOSED").strip().upper()
        if status not in ("OPEN", "CLOSED"):
            status = "CLOSED"
        outcome = str(payload.get("actual_outcome") or ("OPEN" if status == "OPEN" else "MANUAL")).strip().upper()
        if outcome not in ("OPEN", "TP", "SL+", "BE", "SL", "MANUAL"):
            outcome = "MANUAL"

        def _opt_float(k: str) -> Optional[float]:
            v = payload.get(k)
            if v in (None, ""):
                return None
            return float(v)

        volume = float(payload.get("volume") or 0.01)
        entry_price = _opt_float("entry_price")
        close_price = _opt_float("close_price")
        sl_price = _opt_float("sl_price")
        tp_price = _opt_float("tp_price")
        net_pnl = _opt_float("net_pnl")

        opened_at_utc = str(payload.get("opened_at_utc") or now_iso)
        closed_at_utc = str(payload.get("closed_at_utc") or (now_iso if status == "CLOSED" else "")) or None
        duration_seconds = _opt_float("duration_seconds")
        if duration_seconds is None and opened_at_utc and closed_at_utc:
            dt_o = parse_utc_iso(opened_at_utc)
            dt_c = parse_utc_iso(closed_at_utc)
            if dt_o and dt_c and dt_c >= dt_o:
                duration_seconds = round((dt_c - dt_o).total_seconds(), 1)

        rr_planned, rr_realized = compute_rr_metrics(
            side=side,
            entry_price=entry_price,
            sl_price=sl_price,
            tp_price=tp_price,
            close_price=close_price if status == "CLOSED" else None,
        )
        market_session = str(payload.get("market_session") or "").strip() or classify_market_session(opened_at_utc)
        rating = max(0, min(5, int(payload.get("rating") or 0)))

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO trade_journals (
                    journal_id, ticket, symbol, side, source, status, volume,
                    entry_price, close_price, sl_price, tp_price, actual_outcome,
                    net_pnl, rr_planned, rr_realized,
                    opened_at_utc, closed_at_utc, duration_seconds,
                    market_bias, news_condition, market_session,
                    setup_name, entry_reason, exit_notes, emotion_tag, rating,
                    comment, user_edited, created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    jid, ticket, symbol, side, source, status, volume,
                    entry_price, close_price, sl_price, tp_price, outcome,
                    net_pnl, rr_planned, rr_realized,
                    opened_at_utc, closed_at_utc, duration_seconds,
                    str(payload.get("market_bias") or "").strip(),
                    str(payload.get("news_condition") or "").strip(),
                    market_session,
                    str(payload.get("setup_name") or "").strip(),
                    str(payload.get("entry_reason") or "").strip(),
                    str(payload.get("exit_notes") or "").strip(),
                    str(payload.get("emotion_tag") or "").strip(),
                    rating,
                    str(payload.get("comment") or "").strip(),
                    now_iso, now_iso,
                ),
            )
        return self.get_journal_entry(jid) or {}

    def update_journal_entry(self, journal_id: str, updates: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Update an existing journal entry with trader edits and lock user_edited=1."""
        from journal import compute_rr_metrics

        existing = self.get_journal_entry(journal_id)
        if existing is None:
            return None

        merged = dict(existing)
        allowed_str = {
            "symbol", "side", "source", "status", "actual_outcome",
            "opened_at_utc", "closed_at_utc", "market_bias", "news_condition",
            "market_session", "setup_name", "entry_reason", "exit_notes",
            "emotion_tag", "comment",
        }
        allowed_num = {
            "volume", "entry_price", "close_price", "sl_price", "tp_price",
            "net_pnl", "duration_seconds",
        }
        for k, v in updates.items():
            if k in allowed_str and v is not None:
                val = str(v).strip()
                if k in ("side", "source", "status", "actual_outcome"):
                    val = val.upper()
                merged[k] = val if (val or k not in ("opened_at_utc", "side", "source", "status")) else merged[k]
            elif k in allowed_num:
                merged[k] = float(v) if v not in (None, "") else None
            elif k == "rating" and v is not None:
                merged["rating"] = max(0, min(5, int(v)))

        if merged.get("side") not in ("BUY", "SELL"):
            merged["side"] = existing["side"]
        if merged.get("source") not in ("AGENT", "MANUAL"):
            merged["source"] = existing["source"]
        if merged.get("status") not in ("OPEN", "CLOSED"):
            merged["status"] = existing["status"]
        if merged.get("actual_outcome") not in ("OPEN", "TP", "SL+", "BE", "SL", "MANUAL"):
            merged["actual_outcome"] = existing["actual_outcome"]

        rr_planned, rr_realized = compute_rr_metrics(
            side=str(merged["side"]),
            entry_price=merged.get("entry_price"),
            sl_price=merged.get("sl_price"),
            tp_price=merged.get("tp_price"),
            close_price=merged.get("close_price") if merged["status"] == "CLOSED" else None,
        )
        now_iso = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE trade_journals
                SET symbol = ?, side = ?, source = ?, status = ?, volume = ?,
                    entry_price = ?, close_price = ?, sl_price = ?, tp_price = ?,
                    actual_outcome = ?, net_pnl = ?, rr_planned = ?, rr_realized = ?,
                    opened_at_utc = ?, closed_at_utc = ?, duration_seconds = ?,
                    market_bias = ?, news_condition = ?, market_session = ?,
                    setup_name = ?, entry_reason = ?, exit_notes = ?,
                    emotion_tag = ?, rating = ?, comment = ?,
                    user_edited = 1, updated_at_utc = ?
                WHERE journal_id = ?
                """,
                (
                    merged["symbol"], merged["side"], merged["source"], merged["status"],
                    float(merged.get("volume") or 0.0),
                    merged.get("entry_price"), merged.get("close_price"),
                    merged.get("sl_price"), merged.get("tp_price"),
                    merged["actual_outcome"], merged.get("net_pnl"),
                    rr_planned, rr_realized,
                    merged["opened_at_utc"], merged.get("closed_at_utc"),
                    merged.get("duration_seconds"),
                    merged.get("market_bias", ""), merged.get("news_condition", ""),
                    merged.get("market_session", ""), merged.get("setup_name", ""),
                    merged.get("entry_reason", ""), merged.get("exit_notes", ""),
                    merged.get("emotion_tag", ""), int(merged.get("rating") or 0),
                    merged.get("comment", ""), now_iso, journal_id.strip(),
                ),
            )
        return self.get_journal_entry(journal_id)

    def delete_journal_entry(self, journal_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM trade_journals WHERE journal_id = ?",
                (journal_id.strip(),),
            )
            return cur.rowcount > 0

    def list_journal_entries(
        self,
        *,
        days: Optional[int] = None,
        source: Optional[str] = None,
        outcome: Optional[str] = None,
        session: Optional[str] = None,
        status: Optional[str] = None,
        missing_reason_only: bool = False,
        search: Optional[str] = None,
        limit: int = 300,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM trade_journals"
        clauses: list[str] = []
        params: list[Any] = []
        if days is not None and days > 0:
            cutoff = (datetime.now(timezone.utc) - timedelta(days=int(days))).isoformat()
            clauses.append("opened_at_utc >= ?")
            params.append(cutoff)
        if source and source.upper() in ("AGENT", "MANUAL"):
            clauses.append("source = ?")
            params.append(source.upper())
        if outcome and outcome.upper() != "ALL":
            clauses.append("actual_outcome = ?")
            params.append(outcome.upper())
        if session and session.upper() != "ALL":
            clauses.append("market_session LIKE ?")
            params.append(f"%{session.strip()}%")
        if status and status.upper() in ("OPEN", "CLOSED"):
            clauses.append("status = ?")
            params.append(status.upper())
        if missing_reason_only:
            clauses.append("TRIM(COALESCE(entry_reason, '')) = ''")
        if search and search.strip():
            q = f"%{search.strip()}%"
            clauses.append(
                "(CAST(COALESCE(ticket, '') AS TEXT) LIKE ? OR symbol LIKE ? OR setup_name LIKE ? "
                "OR entry_reason LIKE ? OR exit_notes LIKE ? OR market_bias LIKE ? OR news_condition LIKE ? OR emotion_tag LIKE ?)"
            )
            params.extend([q] * 8)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY CASE WHEN status = 'OPEN' THEN 0 ELSE 1 END, opened_at_utc DESC LIMIT ?"
        params.append(max(1, min(1000, limit)))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]
