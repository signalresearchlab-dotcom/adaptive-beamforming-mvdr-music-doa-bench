from __future__ import annotations
import hashlib, math
from pathlib import Path
import numpy as np

def ula_steering_vector(num_elements: int, theta_deg: float, d_over_lambda: float = 0.5) -> np.ndarray:
    """Compute normalized ULA array manifold steering vector a(theta) of shape (M,)."""
    n = np.arange(num_elements, dtype=np.float64)
    phase = -2.0 * math.pi * d_over_lambda * n * math.sin(math.radians(theta_deg))
    return np.exp(1j * phase)

def synthesize_array_snapshots(
    num_elements: int = 16,
    num_snapshots: int = 1024,
    soi_deg: float = 14.0,
    soi_snr_db: float = 12.0,
    jammer_degs: tuple[float, ...] = (-32.0, 46.0),
    jammer_jnr_db: float = 26.0,
    seed: int = 2026,
) -> dict:
    """Synthesize multi-channel complex baseband snapshots X of shape (M, N) with SOI + strong directional jammers."""
    rng = np.random.default_rng(seed)
    a_soi = ula_steering_vector(num_elements, soi_deg)[:, None]
    soi_amp = 10.0 ** (soi_snr_db / 20.0)
    # QPSK SOI waveform
    s_soi = soi_amp * ((2 * rng.integers(0, 2, size=(1, num_snapshots)) - 1)
                       + 1j * (2 * rng.integers(0, 2, size=(1, num_snapshots)) - 1)) / math.sqrt(2.0)

    X_soi = a_soi @ s_soi
    X_jam = np.zeros((num_elements, num_snapshots), dtype=np.complex128)
    jam_amp = 10.0 ** (jammer_jnr_db / 20.0)
    for j_deg in jammer_degs:
        a_j = ula_steering_vector(num_elements, j_deg)[:, None]
        s_j = jam_amp * (rng.normal(0.0, 1.0, (1, num_snapshots)) + 1j * rng.normal(0.0, 1.0, (1, num_snapshots))) / math.sqrt(2.0)
        X_jam += a_j @ s_j

    noise = (rng.normal(0.0, 1.0, (num_elements, num_snapshots)) + 1j * rng.normal(0.0, 1.0, (num_elements, num_snapshots))) / math.sqrt(2.0)
    X_total = X_soi + X_jam + noise

    return {
        "X": X_total,
        "X_soi": X_soi,
        "X_interf_noise": X_jam + noise,
        "s_soi_clean": s_soi.reshape(-1),
        "num_elements": num_elements,
        "soi_deg": soi_deg,
        "jammer_degs": list(jammer_degs),
        "soi_snr_db": soi_snr_db,
        "jammer_jnr_db": jammer_jnr_db,
    }

def estimate_doa_music_and_bartlett(
    X: np.ndarray,
    num_sources: int = 3,
    angle_grid: np.ndarray | None = None,
) -> dict:
    """Compute Bartlett conventional spectrum and high-resolution MUSIC DoA pseudospectrum."""
    M, N = X.shape
    if angle_grid is None:
        angle_grid = np.linspace(-75.0, 75.0, 1501)

    R_xx = (X @ X.conj().T) / float(N)
    eigvals, eigvecs = np.linalg.eigh(R_xx)
    # Sort descending
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    E_noise = eigvecs[:, num_sources:]
    P_noise = E_noise @ E_noise.conj().T

    bartlett_db = np.zeros(len(angle_grid), dtype=np.float64)
    music_db = np.zeros(len(angle_grid), dtype=np.float64)
    for idx, th in enumerate(angle_grid):
        a = ula_steering_vector(M, float(th))
        p_bart = float(np.real(a.conj().T @ R_xx @ a)) / float(M * M)
        denom = max(float(np.real(a.conj().T @ P_noise @ a)), 1e-12)
        bartlett_db[idx] = 10.0 * math.log10(max(p_bart, 1e-15))
        music_db[idx] = 10.0 * math.log10(float(M) / denom)

    bartlett_db -= float(np.max(bartlett_db))
    music_db -= float(np.max(music_db))

    # Extract top `num_sources` local peaks from MUSIC spectrum
    peaks = []
    for k in range(1, len(music_db) - 1):
        if music_db[k] > music_db[k - 1] and music_db[k] > music_db[k + 1] and music_db[k] > -22.0:
            peaks.append((music_db[k], float(angle_grid[k])))
    peaks.sort(reverse=True)
    detected_angles = sorted(round(ang, 2) for _, ang in peaks[:num_sources])

    return {
        "angle_grid": angle_grid,
        "bartlett_db": bartlett_db,
        "music_db": music_db,
        "eigenvalues": eigvals,
        "detected_angles_deg": detected_angles,
    }

def compute_mvdr_beamformer(sim: dict, diag_load: float = 1e-2) -> dict:
    """Compute diagonal-loaded MVDR/Capon weights and compare SINR vs conventional steering."""
    X = sim["X"]
    M, N = X.shape
    soi_deg = sim["soi_deg"]
    R_xx = (X @ X.conj().T) / float(N) + diag_load * np.eye(M, dtype=np.complex128)
    a_soi = ula_steering_vector(M, soi_deg)

    R_inv_a = np.linalg.solve(R_xx, a_soi)
    w_mvdr = R_inv_a / (a_soi.conj().T @ R_inv_a)
    w_conv = a_soi / float(M)

    def measure_sinr_db(w: np.ndarray) -> float:
        p_sig = float(np.mean(np.abs(w.conj().T @ sim["X_soi"]) ** 2))
        p_int = max(float(np.mean(np.abs(w.conj().T @ sim["X_interf_noise"]) ** 2)), 1e-20)
        return round(10.0 * math.log10(p_sig / p_int), 2)

    sinr_conv = measure_sinr_db(w_conv)
    sinr_mvdr = measure_sinr_db(w_mvdr)

    # Evaluate beampattern gain across angles and jammer null depths
    angles = np.linspace(-75.0, 75.0, 1501)
    pat_conv_db = np.array([20.0 * math.log10(max(abs(complex(w_conv.conj().T @ ula_steering_vector(M, float(th)))), 1e-9)) for th in angles])
    pat_mvdr_db = np.array([20.0 * math.log10(max(abs(complex(w_mvdr.conj().T @ ula_steering_vector(M, float(th)))), 1e-9)) for th in angles])

    null_depths = {}
    for j_deg in sim["jammer_degs"]:
        g_null = abs(complex(w_mvdr.conj().T @ ula_steering_vector(M, float(j_deg))))
        null_depths[f"{j_deg:+.1f}_deg"] = round(20.0 * math.log10(max(g_null, 1e-9)), 2)

    return {
        "w_mvdr": w_mvdr,
        "w_conv": w_conv,
        "angles": angles,
        "pat_conv_db": pat_conv_db,
        "pat_mvdr_db": pat_mvdr_db,
        "sinr_conventional_db": sinr_conv,
        "sinr_mvdr_db": sinr_mvdr,
        "sinr_gain_db": round(sinr_mvdr - sinr_conv, 2),
        "jammer_null_gains_db": null_depths,
    }

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
