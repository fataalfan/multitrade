# XAUUSD Multi-Agent Trading Bot (MetaTrader 5 + Gemini API)

Bot trading otomatis untuk **XAUUSD** (timeframe **H1, M5, M1**) di **MetaTrader 5 (Windows)** dengan arsitektur **5 Agent** dan **Scheduler**.

## Arsitektur 5 Agent

1. **Research News Agent (`agents/news_agent.py`)**
   - Memakai Gemini API (`gemini-4-hydrogen`) + `google_search` tool untuk memantau kalender ekonomi USD (FOMC, CPI, NFP, PPI, Fed) & sentimen Gold.
   - Menghasilkan status `risk_level` dan `block_new_trades` (blackout saat news high-impact).
2. **Market Analyst Agent (`agents/analyst_agent.py`)**
   - Membaca playbook aktif dari `skills/xauusd_h1_m5_m1_active.md` dan menganalisa data H1 → M5 → M1 secara top-down.
   - Menghasilkan sinyal terstruktur (`BUY`, `SELL`, `WAIT`, entry, SL, TP, confidence).
3. **Money Management & Risk Agent (`agents/risk_agent.py`)**
   - **100% perhitungan matematis deterministik** (tidak diserahkan ke tebakan AI): menghitung lot eksak dari equity & jarak SL, validasi Risk:Reward, spread filter, jam sesi UTC, batas posisi terbuka, cooldown, dan **daily drawdown kill-switch**.
4. **PnL & Portfolio Auditor Agent (`agents/pnl_agent.py`)**
   - Membaca `account_info`, posisi aktif, dan `history_deals_get` MT5 untuk menghitung floating PnL, realized daily PnL, drawdown %, win rate, dan profit factor.
5. **Meta-Brain / Skill Developer Agent (`agents/meta_brain_agent.py`)**
   - Mengevaluasi jurnal trade + PnL secara berkala dan menyusun proposal pembaruan skill analisa di `skills/proposals/`.
   - **Aman:** Proposal berstatus `PENDING` dan hanya aktif jika Anda menyetujuinya via perintah `promote-skill`.

---

## Persiapan & Instalasi

1. Pastikan **MetaTrader 5** terbuka, sudah login ke **Akun Demo**, dan tombol **Algo Trading** aktif.
2. Pastikan Python **3.10–3.12** (64-bit) tersedia di PowerShell Anda (disarankan 3.11/3.12 untuk `google-genai` terbaru; Python 3.10 kompatibel dengan `google-genai==2.33.0`).
3. Virtual environment `.venv` sudah disiapkan di folder project, atau jika membuat ulang:
   ```powershell
   cd C:\Users\USER\.gemini\antigravity\scratch\mt5-xauusd-agent-bot
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
4. Salin `.env.example` menjadi `.env` lalu buka file `.env` langsung di VS Code (atau editor lain) dan isi `GEMINI_API_KEY`:
   ```powershell
   Copy-Item .env.example .env
   code .env
   ```

> **Default Keamanan:** `DEMO_ONLY=true` dan `DRY_RUN=true` aktif secara default. Pada mode `DRY_RUN=true`, bot menjalankan analisa penuh namun **tidak mengirim order sungguhan** sampai Anda mengubah `DRY_RUN=false` di `.env`.

---

## Perintah CLI

```powershell
# 1. Cek koneksi MT5, akun Demo, dan candle XAUUSD (H1, M5, M1)
python main.py check-mt5

# 2. Tes Research News Agent (Gemini + Google Search)
python main.py news-check

# 3. Jalankan 1 siklus lengkap multi-agent (tambahkan --bypass-prefilter saat tes di luar jam sesi)
python main.py run-once --bypass-prefilter

# 4. Lihat laporan PnL & statistik performa
python main.py pnl-report

# 5. Jalankan Meta-Brain untuk mengevaluasi trade & membuat proposal skill baru
python main.py evolve-skill

# 6. Jika proposal di skills/proposals/ sudah cocok setelah direview:
python main.py promote-skill <proposal_id>

# 7. Jalankan scheduler otomatis 24/5
python main.py run-scheduler

# 8. (Di terminal kedua) Jalankan Web Monitoring Dashboard lokal
python main.py web-dashboard
# Buka di browser: http://127.0.0.1:8000
```

## Web Monitoring Dashboard (Lokal → Siap VPS)

- Jalankan `python main.py web-dashboard` di terminal terpisah sambil `run-scheduler` berjalan.
- Database SQLite menggunakan mode **WAL (`PRAGMA journal_mode=WAL`)** agar aman dibaca web dashboard secara bersamaan saat bot menulis.
- Fitur dashboard: grafik **Equity Curve**, **Daily PnL & Drawdown**, status **News Agent**, timeline keputusan **Analyst (H1/M5/M1) → Money Management → Execution**, tombol **Pause/Resume Trading**, review/approve proposal **Meta-Brain**, dan live log `data/bot.log`.
- **Saat pindah ke VPS:** isi `WEB_DASHBOARD_TOKEN=token_rahasia_anda` di `.env` dan gunakan reverse proxy HTTPS (mis. Caddy / Cloudflare Tunnel) sebelum mengaksesnya dari luar localhost.

---

## 5-State Aggressive Take Order FSM (WebSocket Sub-Second Scalping)

Modul `aggressive_fsm/` memisahkan **Analytical Layer** (`aggressive_fsm/analytical.py`) dan **Execution Layer** (`aggressive_fsm/execution.py`) dengan 5 state wajib (`SCANNING` → `ENTERING` → `TRACKING` → `EXITING` → `COOLDOWN`) dan WebSocket auto-reconnect (`aggressive_fsm/ws_client.py`).

### Cara Menjalankan Mode FSM WebSocket
1. Pastikan seluruh parameter FSM di `.env` sudah sesuai (`VELOCITY_THRESHOLD`, `MAX_SPREAD`, `TRAILING_DISTANCE`, `HARD_SL_DISTANCE`, `REVERSAL_TICKS`, `COOLDOWN_SECONDS`).
2. **Terminal 1** — Jalankan Web Dashboard & WebSocket Tick Stream (`ws://127.0.0.1:8000/ws/ticks`):
   ```powershell
   .\.venv\Scripts\python.exe main.py web-dashboard
   ```
3. **Terminal 2** — Jalankan 5-State Aggressive FSM (`--backend paper` untuk simulasi murni, atau default `mt5`):
   ```powershell
   .\.venv\Scripts\python.exe main.py run-fsm
   ```
