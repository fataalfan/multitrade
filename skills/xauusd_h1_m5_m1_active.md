# XAUUSD Multi-Timeframe Analytical Skill: SMC Sub-Second Scalping (H1 -> M5 -> M1 + Tick)

Version: `2.6.0` (SMC Sub-Second Scalping - Enhanced Pre-News & Chop Filter)

## 1. Macro Bias (H1 Timeframe — Wajib Searah)
- Tentukan arah dominan berdasarkan Break of Structure (BOS) atau Change of Character (CHoCH) terbaru di H1.
- Hanya posisi yang searah bias H1 (One-Way Aligned) yang diizinkan terbuka.
- Jika H1 berada dalam status RANGING, indikator EMA saling berpotongan ketat, atau RSI H1 berada di zona netral (40-60) tanpa struktur bersih, wajib WAIT.
- Pre-News Choppy & Compression Guard: Jika H1 menunjukkan struktur RANGING atau terjadi kompresi volatilitas disertai rilis berita High-Impact USD dalam waktu < 4 jam, dilarang melakukan force-setup dan pertahankan status WAIT total.

## 2. Momentum, Opposing Zone & Exhaustion Guard (M5 Timeframe)
- Struktur M5 harus selaras dengan bias H1.
- Dilarang entry apabila harga saat ini sedang berada tepat di dalam/menyentuh opposing Order Block (OB) atau opposing Fair Value Gap (FVG) M5.
- Extreme RSI Guard: Jika M5 RSI berada di bawah 28 (untuk short) atau di atas 72 (untuk long), dilarang entry sampai terjadi pemulihan (rebound) melewati batas 32 / 68 disertai konfirmasi struktur dan momentum melintasi EMA fast.
- Momentum Exhaustion Guard: Jika M5 RSI mencapai level ekstrim (< 25 untuk short atau > 75 untuk long) menyusul impulse move yang masif, tandai setup sebagai EXHAUSTED dan wajib WAIT hingga terjadi Structural Reset (CHoCH counter-trend atau konsolidasi bersih).

## 3. Sub-Second Execution Trigger (M1 & Tick)
- Cari zona POI aktif berupa irisan M1 Order Block (OB) + M1 Fair Value Gap (FVG) yang belum termitigasi (unmitigated).
- 1 Entry per POI Zone: Zona OB+FVG M1 yang sudah dimasuki atau terkena SL tidak boleh dimasuki ulang.
- Eksekusi dipicu pada level tick saat Ask (BUY) atau Bid (SELL) menyentuh batas terluar zona POI dan terkonfirmasi micro-rejection/reversal velocity (>= 12 points).

## 4. Exit Protection, Auto-BE+, Tick Trailing & Time-Stop
- Initial Stop Loss: Ketat di luar batas zona OB M1 + Spread + 30 points (rentang 150–250 points / $1.50–$2.50).
- Auto Break-Even (BE+): Saat floating profit mencapai max(55 pts, Spread + 20 pts), geser SL ke Entry + 5 points.
- Tick Dynamic Trailing: Setelah BE+ aktif, setiap harga maju >= 15 points, geser SL mengikuti jarak 40 points di belakang harga pasar.
- Hard Take Profit: 300–500 points (default 400 points, rasio 1.5R–2.0R).
- Time-Stop: Close paksa jika stagnan 45–60 detik belum mencapai BE+, atau hold total > 4 menit kecuali sudah terkunci di zona profit trailing.

## 5. Filter Risiko & Frekuensi
- MAX_SPREAD_POINTS <= 45, TRADE_COOLDOWN_SECONDS = 30.
- MAX_OPEN_POSITIONS = 2 (posisi kedua hanya boleh dibuka jika posisi pertama sudah terkunci di BE+).
- News Blackout Window: Nonaktifkan eksekusi total 75 menit sebelum hingga 45 menit sesudah rilis berita High-Impact USD (NFP, CPI, FOMC).