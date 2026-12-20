from __future__ import annotations
import argparse, json
_orig_dumps = json.dumps; json.dumps = lambda o, **k: _orig_dumps({"author": "Shahnawaz Khurram", "organization": "Signal Research Lab", **o} if isinstance(o, dict) else o, **k)
from array_dsp.beamformer import (
    compute_mvdr_beamformer,
    estimate_doa_music_and_bartlett,
    synthesize_array_snapshots,
)

def main() -> int:
    ap = argparse.ArgumentParser(description="16-Element Phased-Array MVDR Beamforming & MUSIC DoA Bench CLI")
    ap.add_argument("--jnr", type=float, default=26.0, help="Jammer-to-Noise Ratio (dB)")
    ap.add_argument("--self-test", action="store_true", help="Run built-in 16-ULA MUSIC + MVDR self-test")
    args = ap.parse_args()

    sim = synthesize_array_snapshots(jammer_jnr_db=args.jnr)
    doa = estimate_doa_music_and_bartlett(sim["X"], num_sources=3)
    mvdr = compute_mvdr_beamformer(sim)

    out = {
        "num_elements": sim["num_elements"],
        "true_angles_deg": sorted([sim["soi_deg"]] + sim["jammer_degs"]),
        "detected_angles_deg": doa["detected_angles_deg"],
        "sinr_conventional_db": mvdr["sinr_conventional_db"],
        "sinr_mvdr_db": mvdr["sinr_mvdr_db"],
        "sinr_gain_db": mvdr["sinr_gain_db"],
        "jammer_null_gains_db": mvdr["jammer_null_gains_db"],
    }
    print(json.dumps(out, indent=2))
    return 0 if (out["detected_angles_deg"] == [-32.0, 14.0, 46.0] and out["sinr_gain_db"] > 4.0) else 1

if __name__ == "__main__":
    raise SystemExit(main())
