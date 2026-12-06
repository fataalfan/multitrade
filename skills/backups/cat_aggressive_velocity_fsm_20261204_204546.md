# Teori Analisa: Aggressive Take Order FSM (Sub-Second)

## Arsitektur 5-State Finite State Machine
1. **SCANNING:** Pantau aliran WebSocket tick (`VELOCITY_WINDOW_MS`), cek `current_spread <= MAX_SPREAD`, deteksi penurunan harga cepat >= `VELOCITY_THRESHOLD` + lonjakan volume.
2. **ENTERING:** Kirim order SELL asynchronous (`Market` / `IOC`) dengan lock anti-duplikat dan pasang Hard SL darurat (`HARD_SL_DISTANCE`) di server.
3. **TRACKING:** Update `lowest_price` & `trailing_stop_price = lowest_price + TRAILING_DISTANCE` di RAM setiap tick + deteksi `REVERSAL_TICKS` uptick beruntun.
4. **EXITING:** Tutup posisi paksa secara instan, batalkan SL sisa, catat PnL, slippage, dan latency eksekusi (ms).
5. **COOLDOWN:** Jeda `COOLDOWN_SECONDS` untuk menghindari whipsaw sebelum kembali ke SCANNING.
