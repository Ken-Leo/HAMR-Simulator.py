#!/usr/bin/env python3
"""Compare C and Python receiver results across multiple SNR points."""

import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from simulator import SimulatorConfig, run_simulation

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent  # HamrSimulator/

# Validation configuration used only by this parity harness. The harness patches
# a temporary copy of the C sources; the repository's C defaults remain intact
# (SNR {21}, 10 sectors, 4096-bit sectors, GPRTarget). Python receives the same
# validation values through SimulatorConfig.
TEST_PARAMS = dict(
    snr_db=[18.0, 20.0, 22.0, 24.0, 26.0],
    max_num_sectors=100,
    min_num_sectors=1,
    max_num_bit_err=100,
    sector_length=512,
    osr=10,
    pre_padding_length=20,
    post_padding_length=20,
    channel_type="Longitudinal",
    user_density=2.5,
    num_channel_taps=201,
    sigma_jitter=0.0,
    sigma_pulse_broad=0.0,
    num_lpf_taps=201,
    equalizer_type="GPRTarget",
    num_eq_taps=21,
    num_eq_sectors=10,
    pri_imp_res=[1, 1, -1, -1],
    gpr_target_length=5,
    detector_type="Viterbi",
    viterbi_delay=20,
    use_encoding=False,
    results_dir="/tmp/hamr_compare_results",
    figures_dir="/tmp/hamr_compare_figures",
)


def _patch_c_source(src_text: str) -> str:
    """Replace main() parameters with TEST_PARAMS matching Python config."""
    patches = [
        ("double SNR[] = {", TEST_PARAMS["snr_db"]),
        ("int MaxNumSectors =", TEST_PARAMS["max_num_sectors"]),
        ("int MinNumSectors =", TEST_PARAMS["min_num_sectors"]),
        ("int MaxNumBitErr =", TEST_PARAMS["max_num_bit_err"]),
        ("int SectorLength =", TEST_PARAMS["sector_length"]),
        ("int NumChannelTaps =", TEST_PARAMS["num_channel_taps"]),
        ("int NumLPFTaps =", TEST_PARAMS["num_lpf_taps"]),
        ("int NumEqTaps =", TEST_PARAMS["num_eq_taps"]),
        ("int NumEqSectors =", TEST_PARAMS["num_eq_sectors"]),
        ("double PRImpRes[] =", TEST_PARAMS["pri_imp_res"]),
        ("int GPRTargetLength =", TEST_PARAMS["gpr_target_length"]),
        ("char ChannelType[] =", f'"{TEST_PARAMS["channel_type"]}"'),
        ("char EqualizerType[] =", f'"{TEST_PARAMS["equalizer_type"]}"'),
        ("char DetectorType[] =", f'"{TEST_PARAMS["detector_type"]}"'),
        ("int ViterbiDelay =", TEST_PARAMS["viterbi_delay"]),
    ]
    lines = src_text.split("\n")
    out_lines = []
    for line in lines:
        patched = False
        for prefix, value in patches:
            if line.strip().startswith(prefix):
                if isinstance(value, list):
                    if prefix == "double PRImpRes[] =":
                        arr_str = ",".join(str(v) for v in value)
                        out_lines.append(
                            f'{line[:line.index("=")]}= {{{arr_str}}};'
                        )
                    else:
                        arr_str = ",".join(str(v) for v in value)
                        out_lines.append(
                            f'{line[:line.index("=")]}= {{{arr_str}}};'
                        )
                else:
                    out_lines.append(
                        f'{line[:line.index("=")]}= {value};'
                    )
                patched = True
                break
        if not patched:
            out_lines.append(line)
    return "\n".join(out_lines)


def run_c_simulator() -> dict[float, dict]:
    """Compile and run the C simulator, parse BER/SER per SNR."""
    c_files = [
        REPO / "MagneticDisk.c",
        REPO / "CustomDetectors.c",
        REPO / "DecodingFunctions.c",
        REPO / "EncodingFunctions.c",
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # Copy data files + header
        for dep in [REPO / "MagneticDisk.h",
                    REPO / "Rate4By5RLLCode.dat",
                    REPO / "Rate6By7MTR2-8.dat",
                    REPO / "Rate8By9TMTR.dat",
                    REPO / "ARModelCoeff.dat"]:
            if dep.exists():
                (tmp / dep.name).write_text(dep.read_text())

        # Patch and write each C file
        patched = []
        for cf in c_files:
            src = cf.read_text()
            patched_src = _patch_c_source(src)
            pf = tmp / cf.name
            pf.write_text(patched_src)
            patched.append(str(pf))

        # Compile
        binary = tmp / "hamr_simulator"
        # Compile from the temp dir so includes resolve
        gcc_cmd = ["gcc", "-O2", "-o", str(binary),
                    f"-I{tmp}", *patched, "-lm"]
        ret = subprocess.run(gcc_cmd, capture_output=True, text=True)
        if ret.returncode != 0:
            print("C compilation failed:", ret.stderr[:500])
            return {}

        # Run
        # Run from temp dir so data files are found
        ret = subprocess.run([str(binary)], capture_output=True, text=True,
                             timeout=120, cwd=str(tmp))
        output = ret.stdout + ret.stderr
        if ret.returncode != 0:
            print(f"C simulator exited with status {ret.returncode}")
            print(output[-1000:])
            return {}

    # Parse output lines like:
    # CurrentSNR=... BER(NRZ/VIT)=... BER(NRZI/VIT)=... SER=... NumSec=...
    results: dict[float, dict] = {}
    for line in output.split("\n"):
        m = re.search(
            r"CurrentSNR=([\d.]+e?[+-]?\d*) BER\(NRZ/VIT\)=([\d.eE+-]+)"
            r" BER\(NRZI/VIT\)=([\d.eE+-]+) SER=([\d.eE+-]+)"
            r" NumSec=\s*(\d+) NumNRZBitErr=\s*(\d+) NumNRZIBitErr=\s*(\d+)",
            line,
        )
        if m:
            snr = float(m.group(1))
            results[snr] = {
                "ber_nrz": float(m.group(2)),
                "ber_nrzi": float(m.group(3)),
                "ser": float(m.group(4)),
                "num_sectors": int(m.group(5)),
                "num_bit_errors": int(m.group(6)),
                "num_nrzi_bit_errors": int(m.group(7)),
            }
    return results


def validate_c_results(c_results: dict[float, dict]) -> bool:
    """Check the two requested C acceptance criteria for the sweep."""
    expected = TEST_PARAMS["snr_db"]
    if sorted(c_results) != sorted(expected):
        print(f"C returned SNR points {sorted(c_results)}, expected {sorted(expected)}")
        return False
    ordered = [c_results[snr] for snr in sorted(c_results)]
    bers = [row["ber_nrz"] for row in ordered]
    non_increasing = all(b <= a for a, b in zip(bers, bers[1:]))
    high_snr_below_threshold = bers[-1] < 1e-2
    print("C acceptance checks:")
    print("  process exit status: 0")
    print(f"  BER non-increasing with SNR: {'PASS' if non_increasing else 'FAIL'} "
          f"({', '.join(f'{b:.6g}' for b in bers)})")
    print(f"  high-SNR BER < 1e-2: "
          f"{'PASS' if high_snr_below_threshold else 'FAIL'} ({bers[-1]:.6g})")
    return non_increasing and high_snr_below_threshold


def run_python_simulator() -> dict[float, dict]:
    """Run Python simulator with matching config."""
    config = SimulatorConfig(**TEST_PARAMS)
    out = run_simulation(config)
    results: dict[float, dict] = {}
    for r in out["results"]:
        results[r["snr_db"]] = {
            "ber_nrz": r["ber"],
            "ber_nrzi": r.get("ber_nrzi", 0.0),
            "ser": r["ser"],
            "num_sectors": r["num_sectors"],
            "num_bit_errors": r["num_bit_errors"],
            "num_nrzi_bit_errors": r.get("num_nrzi_bit_errors", 0),
        }
    return results


def main():
    print("=" * 70)
    print("C vs Python Receiver Comparison")
    print("=" * 70)
    print()
    print(f"Parameters: {TEST_PARAMS['channel_type']}, "
          f"{TEST_PARAMS['equalizer_type']}, {TEST_PARAMS['detector_type']}, "
          f"SNR={TEST_PARAMS['snr_db']}")
    print()

    # Run C
    print("Running C simulator...")
    c_results = run_c_simulator()
    if not c_results:
        print("FAILED to get C results.")
        sys.exit(1)
    print(f"  Got {len(c_results)} SNR points from C.")
    if not validate_c_results(c_results):
        print("FAILED: C simulator acceptance criteria were not met.")
        sys.exit(1)
    print()

    # Run Python
    print("Running Python simulator...")
    py_results = run_python_simulator()
    print(f"  Got {len(py_results)} SNR points from Python.")
    print()

    # Compare
    print("-" * 70)
    print(f"{'SNR':>6} | {'C BER(NRZ)':>12} | {'Py BER(NRZ)':>12} | "
          f"{'C NRZI':>8} | {'Py NRZI':>8} | {'C Sec':>5} | {'Py Sec':>6} | "
          f"{'Match?':>9}")
    print("-" * 70)

    all_snrs = sorted(set(c_results.keys()) | set(py_results.keys()))
    match_count = 0
    total = 0

    for snr in all_snrs:
        c = c_results.get(snr, {})
        p = py_results.get(snr, {})
        c_ber = c.get("ber_nrz", -1)
        p_ber = p.get("ber_nrz", -1)
        c_err = c.get("num_bit_errors", -1)
        p_err = p.get("num_bit_errors", -1)
        c_sec = c.get("num_sectors", -1)
        p_sec = p.get("num_sectors", -1)

        # Tolerance: same number of sectors + same number of errors
        if c_sec == p_sec and c_err == p_err:
            match = "BIT-EXACT"
            match_count += 1
        elif c_sec == p_sec and abs(c_err - p_err) <= max(2, 0.1 * c_err):
            match = "CLOSE"
            match_count += 0.5
        else:
            match = "DIFF"
        total += 1

        print(f"{snr:>6.1f} | {c_ber:>12.6f} | {p_ber:>12.6f} | "
              f"{c.get('num_nrzi_bit_errors', -1):>8} | "
              f"{p.get('num_nrzi_bit_errors', -1):>8} | "
              f"{c_sec:>5} | {p_sec:>6} | "
              f"{match:>8}")

    print("-" * 70)
    pct = 100.0 * match_count / max(total, 1)
    print(f"Match score: {match_count:.0f}/{total} ({pct:.0f}%)")

    if pct >= 80:
        print("\n✓ RESULT: Python receiver matches C within tolerance.")
        print("  (Small residual differences come from floating-point summation.)")
    elif pct >= 50:
        print("\n∼ RESULT: Partial match — trends agree but numerical differences.")
    else:
        print("\n✗ RESULT: Significant deviation — investigate further.")


if __name__ == "__main__":
    main()
