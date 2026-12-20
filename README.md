# 16-Element Phased-Array Adaptive Beamforming (MVDR/Capon) & MUSIC DoA Estimation Bench

Industrial EW, anti-jamming GNSS/SATCOM, and 5G/6G phased-array DSP engine implementing **16-element Uniform Linear Array (ULA) spatial covariance eigen-decomposition**, **high-resolution MUSIC Direction-of-Arrival (DoA) estimation**, and **diagonal-loaded MVDR (Capon) adaptive null-steering**.

## Diagnostic Visualizations

![MUSIC vs Bartlett DoA Spectrum](https://https://githubusercontent.com/signalresearchlab-dotcom/adaptive-beamforming-mvdr-music-doa-bench/main/plots/01_music_vs_bartlett_doa_spectrum.png)
![MVDR Adaptive Beampattern Nulls](https://https://githubusercontent.com/signalresearchlab-dotcom/adaptive-beamforming-mvdr-music-doa-bench/main/plots/02_mvdr_adaptive_beampattern_nulls.png)
![SINR Improvement Across JNR](https://https://githubusercontent.com/signalresearchlab-dotcom/adaptive-beamforming-mvdr-music-doa-bench/main/plots/03_sinr_improvement_across_jnr.png)
![Array Covariance Eigenvalues](https://https://githubusercontent.com/signalresearchlab-dotcom/adaptive-beamforming-mvdr-music-doa-bench/main/plots/04_array_snapshot_iq_and_eigenvalues.png)

## Quickstart & CLI
```bash
pip install numpy matplotlib pytest
pytest -v
python3 -m array_dsp --self-test
python3 generate_artifacts.py
```

## Sample Capture & Provenance
- **IQ File:** `data/ula16_soi14_jammers_m32_p46.cf32` (`complex64`, `16 x 1024` array snapshots: `+14.0°` QPSK SOI + `-32.0°` & `+46.0°` `+26 dB` directional jammers)
- **Audit Report & SHA-256:** `reports/beamforming_benchmark_report.json`
- **Verification Status:** `5/5 pytest` passing (`hardware_status: NOT_EXECUTED`).
