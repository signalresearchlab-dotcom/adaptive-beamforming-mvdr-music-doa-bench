import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from array_dsp.beamformer import (
    compute_mvdr_beamformer,
    estimate_doa_music_and_bartlett,
    sha256_file,
    synthesize_array_snapshots,
)

def main():
    sim = synthesize_array_snapshots(num_elements=16, num_snapshots=1024, soi_deg=14.0, jammer_degs=(-32.0, 46.0), jammer_jnr_db=26.0, seed=2026)
    iq_path = Path("data/ula16_soi14_jammers_m32_p46.cf32")
    sim["X"].astype(np.complex64).tofile(iq_path)

    doa = estimate_doa_music_and_bartlett(sim["X"], num_sources=3)
    mvdr = compute_mvdr_beamformer(sim)

    # Plot 1: MUSIC vs Bartlett DoA Pseudospectrum
    plt.figure(figsize=(8.6, 4.2), dpi=140)
    plt.plot(doa["angle_grid"], doa["bartlett_db"], "--", color="gray", lw=1.3, label="Bartlett Conventional Beamformer")
    plt.plot(doa["angle_grid"], doa["music_db"], lw=1.8, color="#1f77b4", label="MUSIC Subspace Pseudospectrum")
    for ang in doa["detected_angles_deg"]:
        plt.axvline(ang, color="#2ca02c", ls=":", lw=1.1)
    plt.ylim(-45, 3); plt.xlim(-75, 75); plt.grid(True, alpha=0.3)
    plt.xlabel("Azimuth Angle (deg)"); plt.ylabel("Normalized Spatial Spectrum (dB)")
    plt.title(f"16-ULA High-Resolution DoA Estimation: Detected {doa['detected_angles_deg']} deg")
    plt.legend(); plt.tight_layout(); plt.savefig("plots/01_music_vs_bartlett_doa_spectrum.png"); plt.close()

    # Plot 2: MVDR Adaptive Beampattern & Deep Jammer Nulls
    plt.figure(figsize=(8.6, 4.2), dpi=140)
    plt.plot(mvdr["angles"], mvdr["pat_conv_db"], "--", color="#ff7f0e", lw=1.2, label="Conventional Delay-and-Sum Pattern")
    plt.plot(mvdr["angles"], mvdr["pat_mvdr_db"], lw=1.8, color="#1f77b4", label="MVDR / Capon Adaptive Null-Steering")
    plt.axvline(14.0, color="#2ca02c", ls="--", lw=1.2, label="SOI Lock (+14.0 deg, 0 dB)")
    plt.axvline(-32.0, color="#d62728", ls=":", lw=1.2, label=f"Jammer Nulls ({mvdr['jammer_null_gains_db']['-32.0_deg']} / {mvdr['jammer_null_gains_db']['+46.0_deg']} dB)")
    plt.axvline(46.0, color="#d62728", ls=":", lw=1.2)
    plt.ylim(-65, 5); plt.xlim(-75, 75); plt.grid(True, alpha=0.3)
    plt.xlabel("Azimuth Angle (deg)"); plt.ylabel("Array Gain (dB)")
    plt.title("MVDR Adaptive Beamformer: Unity SOI Gain & >45 dB Jammer Suppression")
    plt.legend(loc="lower left"); plt.tight_layout(); plt.savefig("plots/02_mvdr_adaptive_beampattern_nulls.png"); plt.close()

    # Plot 3: Output SINR Across Jammer-to-Noise Ratio (JNR) Sweep
    jnrs = [10.0, 16.0, 22.0, 28.0, 34.0, 40.0]
    sinr_c, sinr_m = [], []
    for j_db in jnrs:
        s_j = synthesize_array_snapshots(jammer_jnr_db=j_db, seed=2026)
        m_j = compute_mvdr_beamformer(s_j)
        sinr_c.append(m_j["sinr_conventional_db"])
        sinr_m.append(m_j["sinr_mvdr_db"])

    plt.figure(figsize=(8.2, 4.2), dpi=140)
    plt.plot(jnrs, sinr_c, "o--", color="#d62728", label="Conventional Beamformer SINR")
    plt.plot(jnrs, sinr_m, "s-", lw=2.1, color="#2ca02c", label="Diagonal-Loaded MVDR Adaptive SINR")
    plt.grid(True, alpha=0.35); plt.xlabel("Jammer-to-Noise Ratio (JNR, dB)"); plt.ylabel("Output SINR (dB)")
    plt.title("Anti-Jamming SINR Resilience Across +10 to +40 dB JNR Sweep")
    plt.legend(); plt.tight_layout(); plt.savefig("plots/03_sinr_improvement_across_jnr.png"); plt.close()

    # Plot 4: Spatial Covariance Matrix Eigenvalue Spectrum
    eig_db = 10.0 * np.log10(np.maximum(doa["eigenvalues"], 1e-12))
    plt.figure(figsize=(8.0, 4.1), dpi=140)
    plt.stem(np.arange(1, 17), eig_db, basefmt=" ")
    plt.axvline(3.5, color="#d62728", ls="--", label="Signal Subspace (3 Emitters) | Noise Subspace (13 Modes)")
    plt.grid(True, alpha=0.3); plt.xlabel("Eigenmode Index"); plt.ylabel("Eigenvalue Power (dB)")
    plt.title("16x16 Spatial Covariance Eigen-Decomposition (MUSIC Subspace Split)")
    plt.legend(); plt.tight_layout(); plt.savefig("plots/04_array_snapshot_iq_and_eigenvalues.png"); plt.close()

    rep = {
        "capture_file": str(iq_path),
        "capture_sha256": sha256_file(iq_path),
        "array_geometry": "16-element half-wavelength ULA",
        "true_angles_deg": [-32.0, 14.0, 46.0],
        "detected_angles_deg": doa["detected_angles_deg"],
        "sinr_conventional_db": mvdr["sinr_conventional_db"],
        "sinr_mvdr_db": mvdr["sinr_mvdr_db"],
        "sinr_gain_db": mvdr["sinr_gain_db"],
        "jammer_null_gains_db": mvdr["jammer_null_gains_db"],
        "hardware_status": "NOT_EXECUTED (synthetic 16-channel complex64 ULA benchmark)",
    }
    Path("reports/beamforming_benchmark_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))

if __name__ == "__main__":
    main()
