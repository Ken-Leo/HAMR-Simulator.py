"""Regression test for the reproducible C/Python validation harness.

The harness patches only a temporary copy of the C sources and compiles a
separate binary.  Running it as a subprocess keeps the C compilation out of
coverage measurement while exercising both the reference acceptance gates
(strictly decreasing BER and high-SNR BER below 1e-2) and the Python parity
report.
"""

import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "experiments" / "compare_c_python.py"


def test_c_validation_sweep_meets_acceptance_criteria():
    proc = subprocess.run(
        [sys.executable, str(HARNESS)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    output = proc.stdout + proc.stderr

    assert proc.returncode == 0, output[-2000:]
    assert "C acceptance checks:" in output
    assert "process exit status: 0" in output
    assert "BER non-increasing with SNR: PASS" in output
    assert "high-SNR BER < 1e-2: PASS" in output
    assert "RESULT: Python receiver matches C within tolerance." in output

    match = re.search(
        r"BER non-increasing with SNR: PASS \(([^)]*)\)", output
    )
    assert match is not None
    bers = [float(value) for value in match.group(1).split(",")]
    assert len(bers) == len(set(bers))
    assert all(b < a for a, b in zip(bers, bers[1:]))
    assert bers[-1] < 1e-2
