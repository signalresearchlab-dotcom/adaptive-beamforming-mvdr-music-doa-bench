import json, subprocess, sys
import numpy as np
from array_dsp.beamformer import (
    compute_mvdr_beamformer,
    estimate_doa_music_and_bartlett,
    synthesize_array_snapshots,
    ula_steering_vector,
)

def test_ula_steering_vector_unit_modulus():
    a = ula_steering_vector(16, 22.5)
    assert a.shape == (16,) and np.allclose(np.abs(a), 1.0)

def test_music_resolves_exact_soi_and_jammer_angles():
    sim = synthesize_array_snapshots(soi_deg=14.0, jammer_degs=(-32.0, 46.0), jammer_jnr_db=26.0)
    doa = estimate_doa_music_and_bartlett(sim["X"], num_sources=3)
    assert doa["detected_angles_deg"] == [-32.0, 14.0, 46.0]

def test_music_resolves_closely_spaced_emitters():
    sim = synthesize_array_snapshots(soi_deg=10.0, jammer_degs=(14.5, -28.0), jammer_jnr_db=22.0, seed=55)
    doa = estimate_doa_music_and_bartlett(sim["X"], num_sources=3)
    assert len(doa["detected_angles_deg"]) == 3
    assert any(abs(ang - 10.0) <= 0.3 for ang in doa["detected_angles_deg"])
    assert any(abs(ang - 14.5) <= 0.3 for ang in doa["detected_angles_deg"])

def test_mvdr_places_deep_nulls_and_boosts_sinr():
    sim = synthesize_array_snapshots(jammer_jnr_db=32.0)
    mvdr = compute_mvdr_beamformer(sim)
    assert mvdr["sinr_gain_db"] > 10.0
    assert mvdr["jammer_null_gains_db"]["-32.0_deg"] < -45.0
    assert mvdr["jammer_null_gains_db"]["+46.0_deg"] < -45.0

def test_cli_self_test():
    r = subprocess.run([sys.executable, "-m", "array_dsp", "--self-test"], capture_output=True, text=True, check=True)
    data = json.loads(r.stdout)
    assert data["detected_angles_deg"] == [-32.0, 14.0, 46.0]
