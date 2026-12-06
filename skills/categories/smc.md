# Teori Analisa: Smart Money Concept (SMC)

## Aturan Utama
- **H1/M5 Struktur:** Identifikasi Break of Structure (BOS) dan Change of Character (CHoCH).
- **Zona POI M1:** Cari Order Block (OB) dan Fair Value Gap (FVG) yang belum termitigasi.
- **Mode Ketat (Konservatif):** Wajib selaras H1 & M5 serta hindari opposing OB/FVG M5.
- **Mode Cepat (Agresif):** Izinkan eksekusi saat harga menyentuh FVG/OB M1 terkonfirmasi atau irisan OB+FVG.

## Auto-Learned Market Lessons (Development Agent)
- **[lsn_smc_ob_fakeout_s_4dd39758] (2026-12-06 08:50 UTC) [OB_FAKEOUT_SWEEP] Filter Order Block dengan Konfirmasi Inducement:** Jangan melakukan entry pada Order Block mentah sebelum terjadi sapuan likuiditas (sweep) pada area swing high/low terdekat. *(Bukti: Terjadi beberapa kali loss akibat entry langsung di fresh Order Block tanpa menunggu liquidity sweep atau inducement terlebih dahulu.)*
- **[lsn_smc_ob_fakeout_s_2722c458] (2026-12-06 09:50 UTC) [OB_FAKEOUT_SWEEP] Konfirmasi Sweeping Likuiditas pada Order Block:** Jangan langsung entry limit pada sentuhan pertama Order Block; wajib menunggu konfirmasi struktur kecil atau liquidity sweep chart pattern sebelum eksekusi. *(Bukti: Analisis histori menunjukkan stop loss sering tersapu di area Order Block dangkal sebelum harga berbalik arah sesuai tren utama.)*
