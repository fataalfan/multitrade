"""Category-based Analyst Skill Manager (SMC, SNR, Price Action, Momentum EMA, and custom theories)."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import Settings


DEFAULT_CATEGORIES: list[dict[str, Any]] = [
    {
        "id": "smc",
        "name": "Smart Money Concept (SMC)",
        "description": "BOS/CHoCH struktur market, Order Block (OB), Fair Value Gap (FVG), dan zona POI M1.",
        "enabled": True,
        "use_in_aggressive": True,
        "use_in_conservative": True,
        "weight": 9,
        "params": {
            "require_htf_alignment": False,
            "require_ob_fvg_overlap": False,
            "check_opposing_m5": False,
            "poi_tolerance_points": 25,
        },
        "default_markdown": """# Teori Analisa: Smart Money Concept (SMC)

## Aturan Utama
- **H1/M5 Struktur:** Identifikasi Break of Structure (BOS) dan Change of Character (CHoCH).
- **Zona POI M1:** Cari Order Block (OB) dan Fair Value Gap (FVG) yang belum termitigasi.
- **Mode Ketat (Konservatif):** Wajib selaras H1 & M5 serta hindari opposing OB/FVG M5.
- **Mode Cepat (Agresif):** Izinkan eksekusi saat harga menyentuh FVG/OB M1 terkonfirmasi atau irisan OB+FVG.
""",
    },
    {
        "id": "snr",
        "name": "Support & Resistance (SNR)",
        "description": "Level swing horizontal Support/Resistance H1 & M5 untuk bounce/rejection dan breakout-retest.",
        "enabled": True,
        "use_in_aggressive": True,
        "use_in_conservative": True,
        "weight": 8,
        "params": {
            "zone_tolerance_points": 35,
            "lookback_bars": 80,
            "require_bounce_confirmation": True,
        },
        "default_markdown": """# Teori Analisa: Support & Resistance (SNR)

## Aturan Utama
- **Identifikasi Level:** Tandai Swing High (Resistance) dan Swing Low (Support) terdekat di M5/H1.
- **Entry BUY (Support Bounce):** Saat Bid/Ask menyentuh zona Support dengan toleransi zona dan mulai memantul naik.
- **Entry SELL (Resistance Rejection):** Saat Bid menyentuh zona Resistance dengan toleransi zona dan mulai turun.
""",
    },
    {
        "id": "price_action",
        "name": "Price Action & Candlestick",
        "description": "Pola candle rejection (Pin Bar), Bullish/Bearish Engulfing, dan sweep likuiditas M1/M5.",
        "enabled": True,
        "use_in_aggressive": True,
        "use_in_conservative": True,
        "weight": 7,
        "params": {
            "min_wick_ratio": 1.6,
            "allow_engulfing": True,
            "allow_pinbar": True,
        },
        "default_markdown": """# Teori Analisa: Price Action & Candlestick

## Aturan Utama
- **Pin Bar / Wick Rejection:** Sumbu (wick) minimal 1.6x ukuran body candle sebagai tanda penolakan harga.
- **Engulfing:** Candle M1 terbaru menutup menelan seluruh body candle sebelumnya searah momentum.
- **Validasi Tick:** Konfirmasi arah tick sejalan dengan penutupan pola candle M1.
""",
    },
    {
        "id": "momentum_ema",
        "name": "Trend & Momentum (EMA + RSI)",
        "description": "EMA 9/21 M1 & EMA 20/50 M5 pullback/crossover serta filter momentum RSI(14).",
        "enabled": True,
        "use_in_aggressive": True,
        "use_in_conservative": True,
        "weight": 7,
        "params": {
            "ema_fast": 9,
            "ema_slow": 21,
            "rsi_buy_min": 42.0,
            "rsi_buy_max": 68.0,
            "rsi_sell_min": 32.0,
            "rsi_sell_max": 58.0,
        },
        "default_markdown": """# Teori Analisa: Trend & Momentum (EMA + RSI)

## Aturan Utama
- **Micro Trend M1:** EMA 9 di atas EMA 21 mendukung BUY; EMA 9 di bawah EMA 21 mendukung SELL.
- **Pullback & Momentum:** Harga menyentuh/rebound dari area EMA 9/21 dengan RSI(14) berada di zona sehat (tidak ekstrem jenuh).
""",
    },
    {
        "id": "aggressive_velocity_fsm",
        "name": "Aggressive Take Order FSM (Sub-Second SELL)",
        "description": "Finite State Machine 5-state (SCANNING -> ENTERING -> TRACKING -> EXITING -> COOLDOWN) berbasis WebSocket tick velocity, volume surge, RAM trailing, dan micro-reversal.",
        "enabled": True,
        "use_in_aggressive": True,
        "use_in_conservative": False,
        "weight": 10,
        "params": {
            "velocity_window_ms": 600,
            "velocity_threshold": 0.45,
            "max_spread": 0.45,
            "trailing_distance": 0.40,
            "hard_sl_distance": 2.00,
            "reversal_ticks": 3,
            "cooldown_seconds": 5,
        },
        "default_markdown": """# Teori Analisa: Aggressive Take Order FSM (Sub-Second)

## Arsitektur 5-State Finite State Machine
1. **SCANNING:** Pantau aliran WebSocket tick (`VELOCITY_WINDOW_MS`), cek `current_spread <= MAX_SPREAD`, deteksi penurunan harga cepat >= `VELOCITY_THRESHOLD` + lonjakan volume.
2. **ENTERING:** Kirim order SELL asynchronous (`Market` / `IOC`) dengan lock anti-duplikat dan pasang Hard SL darurat (`HARD_SL_DISTANCE`) di server.
3. **TRACKING:** Update `lowest_price` & `trailing_stop_price = lowest_price + TRAILING_DISTANCE` di RAM setiap tick + deteksi `REVERSAL_TICKS` uptick beruntun.
4. **EXITING:** Tutup posisi paksa secara instan, batalkan SL sisa, catat PnL, slippage, dan latency eksekusi (ms).
5. **COOLDOWN:** Jeda `COOLDOWN_SECONDS` untuk menghindari whipsaw sebelum kembali ke SCANNING.
""",
    },
    {
        "id": "strict_execution_rules",
        "name": "STRICT EXECUTION RULES",
        "description": "Protokol Hybrid Trend Following (H4 EMA 50/200 + ATR) + SMC Fresh POI (H1 Golden Pocket/OB) + Micro Trigger M15 (Sweep/CHoCH/PA+Vol) & validasi R:R >= 1:2.",
        "enabled": True,
        "use_in_aggressive": True,
        "use_in_conservative": True,
        "weight": 10,
        "params": {
            "ema_fast": 50,
            "ema_slow": 200,
            "max_ema_atr_distance": 3.0,
            "choppy_crossovers_max": 3,
            "require_fresh_poi": True,
            "min_trigger_confirmations": 2,
            "min_pinbar_wick_ratio": 2.0,
            "sl_atr_buffer": 0.2,
            "tp1_rr_ratio": 1.5,
            "min_rr_ratio": 2.0,
            "tp_rr_ratio": 3.0,
        },
        "default_markdown": """# STRICT EXECUTION RULES (Hybrid Trend Following + SMC)

## ROLE
Autonomous Technical Analysis & Execution Agent yang memvalidasi setup trading secara objektif berdasarkan protokol Hybrid (Trend Following H4 + SMC H1/M15) dengan output terstruktur (atau `WAIT`).

## STEP 1: MACRO BIAS FILTER (Timeframe H4)
- **BULLISH BIAS:** Harga saat ini > EMA 200 DAN EMA 50 > EMA 200, serta struktur membentuk Higher High (HH) & Higher Low (HL) -> HANYA cari setup LONG/BUY.
- **BEARISH BIAS:** Harga saat ini < EMA 200 DAN EMA 50 < EMA 200, serta struktur membentuk Lower Low (LL) & Lower High (LH) -> HANYA cari setup SHORT/SELL.
- **NO-TRADE ZONE:** Jika harga memotong EMA 200 bolak-balik (sideways/choppy) atau jarak harga terlalu jauh dari EMA 50 (> 3x ATR), batalkan analisis dan output `WAIT`.

## STEP 2: POINT OF INTEREST / POI (Timeframe H1)
- Identifikasi zona Demand/Order Block (LONG) atau Supply/Order Block (SHORT) yang masih **FRESH** (belum pernah disentuh ulang).
- Prioritaskan zona yang bertepatan dengan area **Fibonacci Golden Pocket (0.618 - 0.786)** atau area **Pullback EMA 50**.

## STEP 3: MICRO ENTRY TRIGGER (Timeframe M15)
Eksekusi HANYA valid jika harga masuk ke POI H1 dan memenuhi minimal 2 dari 3 syarat:
1. **Liquidity Sweep:** Harga menembus swing low/high minor dengan wick panjang lalu ditutup kembali di dalam struktur.
2. **Market Structure Shift (CHoCH):** Muncul candle impulsif berbadan penuh yang menembus struktur minor berlawanan arah tren koreksi, meninggalkan FVG.
3. **Price Action Confirmation:** Muncul pola Bullish/Bearish Engulfing atau Pin Bar (ekor minimal 2x badan candle) disertai volume di atas rata-rata 20 candle terakhir.

## STEP 4: RISK & ORDER PARAMETERS
- **Entry Price:** Limit order di area FVG/OB M15 atau Market order setelah candle konfirmasi ditutup.
- **Stop Loss (SL):** Di luar ekstrem wick Liquidity Sweep / Distal Line zona OB + buffer (`0.2x ATR`).
- **Take Profit (TP):**
  - TP 1 (50% posisi): Di swing high/low terdekat (minimal R:R `1:1.5`).
  - TP 2 (50% posisi): Di zona likuiditas berlawanan berikutnya (minimal R:R `1:3`).
- **INVALIDASI:** Jika Risk-to-Reward Ratio ke TP akhir `< 1:2`, BATALKAN setup dan output `WAIT`.
""",
    },
    {
        "id": "tp_trailing",
        "name": "TP Trailing (Take Profit Ikut Bergeser)",
        "description": (
            "Skill manajemen posisi: TP ikut digeser searah market beriringan dengan SL trailing "
            "(aktif setelah Auto-BE+). Ritme Agresif vs Konservatif diatur terpisah."
        ),
        "enabled": True,
        "use_in_aggressive": True,
        "use_in_conservative": True,
        "weight": 6,
        "params": {
            "agg_tp_follow_ratio": 1.0,
            "agg_tp_lead_points": 150,
            "agg_tp_extend_step_points": 20,
            "agg_tp_max_distance_points": 800,
            "cons_tp_follow_ratio": 0.6,
            "cons_tp_lead_points": 80,
            "cons_tp_extend_step_points": 15,
            "cons_tp_max_distance_points": 300,
        },
        "default_markdown": """# Skill Manajemen Posisi: TP Trailing

Skill ini TIDAK mencari entry. Ia hanya mengelola posisi yang sudah terbuka dan sudah mengunci Auto-BE+.

## Cara Kerja
- **Searah dengan SL Trailing:** setiap kali SL trailing bergeser `X` points mengikuti harga, TP ikut digeser
  `X * follow_ratio` points ke arah yang sama (BUY naik, SELL turun) dalam satu perintah modify yang sama.
- **Lead Guard:** jika harga sudah terlalu dekat ke TP (jarak < `lead_points`), TP didorong menjauh agar
  jarak harga ke TP kembali sebesar `lead_points` (minimal selisih `extend_step_points` supaya tidak spam modify).
- **Batas Jarak:** TP tidak pernah lebih jauh dari `max_distance_points` dari harga berjalan, dan TP tidak pernah
  digeser mundur (mendekati harga) oleh skill ini.

## Ritme Mode
- **Agresif (`agg_*`)**: `follow_ratio` 1.0, lead jauh (150 pts) -> membiarkan profit berlari saat tren lancar.
- **Konservatif (`cons_*`)**: `follow_ratio` 0.6, lead dekat (80 pts) -> TP merapat sehingga profit lebih cepat diamankan.

## Catatan
- Matikan skill (OFF) untuk kembali ke TP tetap bawaan saat entry.
- Skill ini tidak memengaruhi backtest atau seleksi sinyal entry.
""",
    },
    {
        "id": "chart_patterns",
        "name": "Chart Patterns (Reversal, Continuation & Bilateral)",
        "description": "Deteksi pola grafik XAUUSD: Head & Shoulders, Double/Triple Top-Bottom, Wedge, Flag/Pennant, Cup & Handle, Rectangle, Triangle & Megaphone.",
        "enabled": True,
        "use_in_aggressive": True,
        "use_in_conservative": True,
        "weight": 8,
        "params": {
            "enable_reversal": True,
            "enable_continuation": True,
            "enable_bilateral": True,
            "require_htf_alignment": False,
            "lookback_bars": 60,
            "level_tolerance_points": 30,
            "min_breakout_points": 8,
        },
        "default_markdown": """# Teori Analisa: Chart Patterns (Disesuaikan untuk XAUUSD Spot)

Detektor struktur geometris M5 & M1 yang memvalidasi konfirmasi **breakout neckline / garis tren** (bukan menebak sebelum tembus) agar aman terhadap noise gold.

## A. Reversal Patterns (Pembalikan Arah)
- **Head and Shoulders / Inverse H&S:** 3 puncak/lembah (tengah paling ekstrem) -> entry saat neckline ditembus sesuai arah pembalikan.
- **Double Top (M) / Double Bottom (W) & Triple Top / Triple Bottom:** Uji support/resistance sejajar 2–3x dalam toleransi `level_tolerance_points`, entry saat support/resistance tengah jebol.
- **Rising Wedge (Bearish) & Falling Wedge (Bullish):** Dua garis tren menyempit miring searah; entry saat garis penyangga tembus berlawanan arah kemiringan.
- **Rounding Bottom (Saucer) / Rounding Top:** Transisi kurva melengkung bertahap (U / kubah) lalu breakout bibir pola.
- **Diamond Top / Bottom & Bump and Run / Island Reversal:** Pelebaran lalu penyempitan volatilitas (Diamond) di akhir tren; *Island Reversal* disesuaikan untuk spot CFD 24 jam (dipicu oleh gap pembukaan sesi/weekend atau isolasi impuls ekstrem).

## B. Continuation Patterns (Penerusan Arah)
- **Bullish / Bearish Flag & Pennant:** Tiang impuls kuat (`flagpole` >= 2.5x ATR) diikuti konsolidasi sempit dalam kanal atau segitiga kecil, entry saat breakout searah tiang.
- **Cup and Handle / Inverse Cup and Handle:** Dasar membulat + koreksi ringan (`handle`) tidak lebih dalam dari ~55% cangkir, entry saat bibir cangkir tembus.
- **Bullish / Bearish Rectangle & Measured Move:** Konsolidasi horizontal sejajar di tengah tren berjalan (`A-B -> B-C -> breakout C-D`).

## C. Bilateral Patterns (Dua Arah / Breakout)
- **Symmetrical Triangle:** Higher Lows + Lower Highs menuju apex -> ikuti arah breakout valid.
- **Ascending Triangle (Bias Bullish) & Descending Triangle (Bias Bearish):** Satu sisi datar + sisi lain menekan; entry mengikuti sisi yang benar-benar tembus.
- **Broadening Formation (Megaphone):** Pelebaran swing High & Low (volatilitas tinggi); tunggu breakout garis batas luar dengan konfirmasi `min_breakout_points`.

## Aturan Penyesuaian Web & Eksekusi
- Aktifkan `require_htf_alignment` jika ingin Chart Pattern M5/M1 hanya mengeksekusi setup yang searah dengan bias `H1`.
- Gunakan `level_tolerance_points` lebih besar di sesi volatil agar puncak/lembah XAUUSD yang sedikit meleset tetap terbaca akurat.
""",
    },
    {
        "id": "candlestick_patterns",
        "name": "Candlestick Models (Single, Double & Multi)",
        "description": "Psikologi candle OHLC lengkap (1, 2, 3+ lilin): Doji, Hammer/Shooting Star, Marubozu, Engulfing, Harami, Piercing/Dark Cloud, Morning/Evening Star, Soldiers/Crows & Three Methods.",
        "enabled": True,
        "use_in_aggressive": True,
        "use_in_conservative": True,
        "weight": 8,
        "params": {
            "enable_single": True,
            "enable_double": True,
            "enable_triple_multi": True,
            "require_trend_context": True,
            "scan_m5": True,
            "scan_m1": True,
            "min_wick_ratio": 2.0,
            "level_tolerance_points": 8,
            "gap_tolerance_points": 5,
            "doji_max_body_ratio": 0.12,
        },
        "default_markdown": """# Teori Analisa: Candlestick Models (Disesuaikan untuk XAUUSD Spot)

Validasi sinyal psikologi harga OHLC pada candle **tertutup** (`M5` & `M1`) plus konfirmasi arah tick berjalan. Parameter `require_trend_context` membedakan pola identik sesuai posisi trennya.

## A. Single Candlestick Patterns (1 Lilin)
- **Pembalikan Bawah (saat Downtrend):** `Hammer`, `Inverted Hammer`, `Dragonfly Doji` (bentuk T), `Bullish Belt Hold`.
- **Pembalikan Atas (saat Uptrend):** `Hanging Man`, `Shooting Star`, `Gravestone Doji` (T terbalik), `Bearish Belt Hold`.
- **Momentum Dominan:** `Bullish Marubozu` & `Bearish Marubozu` (body >= 85% range nyaris tanpa shadow).
- **Indecision (Filter Netral — tidak membuka posisi sendiri):** `Standard Doji`, `Long-Legged Doji`, `Four-Price Doji`, `Spinning Top`, `High Wave`.

## B. Double Candlestick Patterns (2 Lilin)
- **Engulfing:** `Bullish Engulfing` & `Bearish Engulfing` (body candle ke-2 menelan body sebelumnya).
- **Harami & Variannya:** `Bullish/Bearish Harami`, `Harami Cross` (candle ke-2 Doji), `Homing Pigeon`.
- **Penetrasi & Penolakan Level:** `Piercing Line` (>50% candle merah), `Dark Cloud Cover` (>50% candle hijau), `Tweezer Bottom / Top` (low/high sejajar), `Matching Low / High`, `Bullish/Bearish Kicker`, `Counterattack Lines`.
- *Catatan Spot XAUUSD:* Pola berbasis gap menggunakan `gap_tolerance_points` agar tetap responsif di feed broker spot 24 jam yang jarang membentuk gap lebar.

## C. Triple & Multi-Candlestick Patterns (3–5 Lilin)
- **Bintang Pembalikan:** `Morning Star`, `Evening Star`, `Morning / Evening Doji Star`, `Abandoned Baby`, `Tri-Star`.
- **Konfirmasi Beruntun:** `Three White Soldiers`, `Three Black Crows`, `Advance Block` (pelemahan uptrend), `Three Inside Up/Down`, `Three Outside Up/Down`, `Stick Sandwich`.
- **Penerusan Multi-Candle:** `Rising Three Methods`, `Falling Three Methods`, `Mat Hold`, `Upside / Downside Tasuki Gap`.
""",
    },
    {
        "id": "rbr_dbd",
        "name": "Rally-Base-Rally / Drop-Base-Drop (Fast Momentum)",
        "description": "Menangkap pergerakan cepat institusional: Rally-Base-Rally (BUY) & Drop-Base-Drop (SELL). Disesuaikan otomatis untuk ritme Agresif (breakout) & Konservatif (retest + HTF).",
        "enabled": True,
        "use_in_aggressive": True,
        "use_in_conservative": True,
        "weight": 9,
        "params": {
            "scan_m5": True,
            "scan_m1": True,
            "lookback_bars": 32,
            "max_base_bars": 3,
            "base_max_atr_mult": 0.95,
            "zone_tolerance_points": 18,
            "agg_min_impulse_atr_mult": 1.3,
            "agg_allow_momentum_breakout": True,
            "agg_require_retest": False,
            "agg_require_htf_alignment": False,
            "cons_min_impulse_atr_mult": 1.8,
            "cons_allow_momentum_breakout": False,
            "cons_require_retest": True,
            "cons_require_htf_alignment": True,
        },
        "default_markdown": """# Teori Analisa: Rally-Base-Rally (RBR) & Drop-Base-Drop (DBD)

Menangkap fase pergerakan harga cepat berbasis Supply & Demand lanjutan (*Continuation Impulsive Zone*).

## Struktur Pola
- **Rally-Base-Rally (RBR — BUY):** Dorongan naik cepat (`Leg-In >= min_impulse_atr_mult * ATR`), jeda konsolidasi sempit 1–3 candle (`Base <= base_max_atr_mult * ATR`), lalu ledakan naik menembus puncak Base (`Leg-Out`).
- **Drop-Base-Drop (DBD — SELL):** Kebalikannya: jatuh tajam -> konsolidasi sempit (`Base`) -> jatuh lanjutan menembus dasar Base.

## Penyesuaian Mode Agresif vs Konservatif
- **Mode Agresif (`agg_*`):** Mengizinkan entry langsung saat **breakout Leg-Out** terjadi (`agg_allow_momentum_breakout=True`) maupun retest cepat ke zona Base (`min_impulse_atr_mult=1.3`).
- **Mode Konservatif (`cons_*`):** Wajib dorongan lebih kuat (`1.8x ATR`), searah struktur `H1` (`cons_require_htf_alignment=True`), dan menunggu harga **retest kembali ke Base Demand/Supply** (`cons_require_retest=True`) dengan R:R ketat.
""",
    },
    {
        "id": "layering",
        "name": "Smart Layering (Pyramiding Searah)",
        "description": "Menambah layer posisi searah ketika tren berjalan lancar dan posisi sebelumnya sudah aman (Auto-BE+). Disesuaikan untuk mode Agresif & Konservatif.",
        "enabled": True,
        "use_in_aggressive": True,
        "use_in_conservative": True,
        "weight": 7,
        "params": {
            "agg_max_layers": 3,
            "agg_step_points": 75,
            "agg_min_profit_points": 75,
            "agg_lot_scale": 0.75,
            "agg_require_be_locked": True,
            "agg_require_htf_alignment": False,
            "agg_cooldown_seconds": 15,
            "cons_max_layers": 2,
            "cons_step_points": 120,
            "cons_min_profit_points": 120,
            "cons_lot_scale": 0.50,
            "cons_require_be_locked": True,
            "cons_require_htf_alignment": True,
            "cons_cooldown_seconds": 25,
        },
        "default_markdown": """# Skill Manajemen Posisi: Smart Layering (Pyramiding Aman)

Skill ini **bukan martingale**: layering **DILARANG** menambah posisi saat floating minus atau melawan arah. Layer baru hanya dibuka searah ketika posisi berjalan sudah terbukti profit & aman.

## Syarat Ketat Layering
1. Seluruh posisi terbuka berada di arah yang sama (`BUY` semua atau `SELL` semua).
2. Jika `require_be_locked = true`, seluruh posisi sebelumnya **wajib sudah terkunci BE+** sebelum layer tambahan dibuka.
3. Jarak harga telah melaju minimal `step_points` dan profit minimal `min_profit_points` dari layer terakhir.
4. Tidak ada blackout berita, spread aman (`<= max_spread_points`), drawdown aman, dan Master Agent (jika aktif) menyetujui.
5. Ukuran lot layer berikutnya mengecil sesuai `lot_scale` agar rata-rata harga tetap sehat.

## Mode Agresif vs Konservatif
- **Agresif (`agg_*`):** Maks 3 layer, jarak step 75 pts, lot scale `0.75x`, cooldown 15 detik.
- **Konservatif (`cons_*`):** Maks 2 layer, jarak step lebar 120 pts, lot scale `0.50x`, wajib selaras trend `H1/M5` (`cons_require_htf_alignment=True`).
""",
    },
]

# Kategori yang hanya mengelola posisi terbuka (bukan sumber sinyal entry).
MANAGEMENT_CATEGORY_IDS: frozenset[str] = frozenset({"tp_trailing", "layering"})


class SkillManager:
    """Manages theory-categorized analytical skills, parameters, and backups."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.categories_dir = settings.skills_dir / "categories"
        self.registry_path = settings.skills_dir / "categories.json"
        self.ensure_initialized()

    def ensure_initialized(self) -> None:
        self.settings.ensure_dirs()
        self.categories_dir.mkdir(parents=True, exist_ok=True)
        if not self.registry_path.exists():
            items = []
            for cat in DEFAULT_CATEGORIES:
                md_path = self.categories_dir / f"{cat['id']}.md"
                if not md_path.exists():
                    md_path.write_text(cat["default_markdown"], encoding="utf-8")
                items.append(
                    {
                        "id": cat["id"],
                        "name": cat["name"],
                        "description": cat["description"],
                        "enabled": cat["enabled"],
                        "use_in_aggressive": cat["use_in_aggressive"],
                        "use_in_conservative": cat["use_in_conservative"],
                        "weight": cat["weight"],
                        "params": cat["params"],
                    }
                )
            self._save_registry(items)

        else:
            items = json.loads(self.registry_path.read_text(encoding="utf-8"))
            existing_ids = {x["id"] for x in items}
            changed = False
            for cat in DEFAULT_CATEGORIES:
                if cat["id"] not in existing_ids:
                    md_path = self.categories_dir / f"{cat['id']}.md"
                    if not md_path.exists():
                        md_path.write_text(cat["default_markdown"], encoding="utf-8")
                    items.append(
                        {
                            "id": cat["id"],
                            "name": cat["name"],
                            "description": cat["description"],
                            "enabled": cat["enabled"],
                            "use_in_aggressive": cat["use_in_aggressive"],
                            "use_in_conservative": cat["use_in_conservative"],
                            "weight": cat["weight"],
                            "params": cat["params"],
                        }
                    )
                    changed = True
            if changed:
                self._save_registry(items)

    def _load_registry(self) -> list[dict[str, Any]]:
        self.ensure_initialized()
        return json.loads(self.registry_path.read_text(encoding="utf-8"))

    def _save_registry(self, items: list[dict[str, Any]]) -> None:
        self.registry_path.write_text(json.dumps(items, indent=2), encoding="utf-8")

    def list_categories(self) -> list[dict[str, Any]]:
        items = self._load_registry()
        result: list[dict[str, Any]] = []
        for item in items:
            md_path = self.categories_dir / f"{item['id']}.md"
            markdown = md_path.read_text(encoding="utf-8") if md_path.exists() else ""
            result.append({**item, "markdown": markdown})
        return result

    def get_category(self, category_id: str) -> dict[str, Any]:
        for item in self.list_categories():
            if item["id"] == category_id:
                return item
        raise ValueError(f"Kategori skill '{category_id}' tidak ditemukan.")

    def update_category(
        self,
        category_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        enabled: bool | None = None,
        use_in_aggressive: bool | None = None,
        use_in_conservative: bool | None = None,
        weight: int | None = None,
        params: dict[str, Any] | None = None,
        markdown: str | None = None,
    ) -> dict[str, Any]:
        items = self._load_registry()
        target = next((x for x in items if x["id"] == category_id), None)
        if target is None:
            raise ValueError(f"Kategori skill '{category_id}' tidak ditemukan.")

        if name is not None:
            target["name"] = name.strip()
        if description is not None:
            target["description"] = description.strip()
        if enabled is not None:
            target["enabled"] = bool(enabled)
        if use_in_aggressive is not None:
            target["use_in_aggressive"] = bool(use_in_aggressive)
        if use_in_conservative is not None:
            target["use_in_conservative"] = bool(use_in_conservative)
        if weight is not None:
            target["weight"] = max(1, min(10, int(weight)))
        if params is not None:
            merged = dict(target.get("params") or {})
            merged.update(params)
            target["params"] = merged

        self._save_registry(items)

        if markdown is not None:
            md_path = self.categories_dir / f"{category_id}.md"
            if md_path.exists():
                stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                backup = self.settings.backups_dir / f"cat_{category_id}_{stamp}.md"
                shutil.copy2(md_path, backup)
            md_path.write_text(markdown, encoding="utf-8")

        return self.get_category(category_id)

    def create_category(
        self,
        *,
        category_id: str,
        name: str,
        description: str,
        markdown: str,
        weight: int = 5,
        use_in_conservative: bool = True,
        use_in_aggressive: bool = False,
    ) -> dict[str, Any]:
        clean_id = "".join(ch for ch in category_id.lower().replace(" ", "_") if ch.isalnum() or ch == "_")
        if not clean_id:
            raise ValueError("ID kategori tidak valid.")
        items = self._load_registry()
        if any(x["id"] == clean_id for x in items):
            raise ValueError(f"Kategori '{clean_id}' sudah ada.")

        md_path = self.categories_dir / f"{clean_id}.md"
        md_path.write_text(markdown, encoding="utf-8")
        items.append(
            {
                "id": clean_id,
                "name": name.strip() or clean_id.upper(),
                "description": description.strip(),
                "enabled": True,
                "use_in_aggressive": use_in_aggressive,
                "use_in_conservative": use_in_conservative,
                "weight": max(1, min(10, int(weight))),
                "params": {},
            }
        )
        self._save_registry(items)
        return self.get_category(clean_id)

    def get_registry_entry(self, category_id: str) -> dict[str, Any] | None:
        """Lightweight registry lookup (no Markdown file reads) safe for tick-level loops."""
        for item in self._load_registry():
            if item.get("id") == category_id:
                return item
        return None

    def build_combined_conservative_playbook(self) -> str:
        """Assemble all enabled conservative theory playbooks sorted by weight."""
        cats = [
            c
            for c in self.list_categories()
            if c.get("enabled")
            and c.get("use_in_conservative")
            and c.get("id") not in MANAGEMENT_CATEGORY_IDS
        ]
        cats.sort(key=lambda c: int(c.get("weight", 5)), reverse=True)
        if not cats:
            if self.settings.active_skill_path.exists():
                return self.settings.active_skill_path.read_text(encoding="utf-8")
            return "No active categories enabled; default to WAIT."

        sections = [
            "# XAUUSD Multi-Theory Analyst Playbook (H1 -> M5 -> M1)\n"
            "Synthesize signals across the active theory categories below, respecting higher-weight theories.\n"
        ]
        for c in cats:
            sections.append(
                f"## Category: {c['name']} (id={c['id']}, weight={c['weight']}/10)\n"
                f"Parameters: `{json.dumps(c.get('params', {}))}`\n\n"
                f"{c.get('markdown', '')}\n"
            )
        return "\n---\n\n".join(sections)
