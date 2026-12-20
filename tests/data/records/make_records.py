# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Write the synthetic ground-motion records of tests/data/records.

Usage: python tests/data/records/make_records.py

Every value is a sampled sine, so a test can check what a reader returns against the
closed form. No recorded ground motion is used. The files follow the layouts that
fall_n::bc::Accelerogram reads:

  knet_sine.EW    K-NET ASCII: a 17-line header ("key  value", CRLF line ends as NIED
                  writes them) followed by integer counts, eight per line ("%8d ", LF).
                  a(t) = 100 sin(2 pi 6.25 t) gal plus an offset of -2000 counts, 64 samples
                  at 100 Hz (four periods). Counts are round(a / q) with
                  q = 3920/6182761 gal per count, the scale factor printed in the header.
  cosmos_sine.v2  COSMOS Volume 2: a text header, an integer and a real parameter block, then
                  the acceleration, velocity and displacement blocks, values in fields of ten
                  characters, eight per line (8F10.3), CRLF line ends.
                  a(t) = 250 sin(2 pi 5 t) cm/s^2, 50 samples at 0.01 s (two and a half
                  periods), so the last line of each block holds two values.

The SHA-256 of every file is printed so README.md can be updated.
"""
from __future__ import annotations

import hashlib
import math
import pathlib

HERE = pathlib.Path(__file__).resolve().parent

KNET_AMPLITUDE = 100.0         # gal
KNET_FREQUENCY = 6.25          # Hz
KNET_RATE = 100                # samples per second
KNET_SAMPLES = 64
KNET_OFFSET = -2000            # counts
KNET_NUMERATOR = 3920          # gal
KNET_DENOMINATOR = 6182761     # counts

COSMOS_AMPLITUDE = 250.0       # cm/s^2
COSMOS_FREQUENCY = 5.0         # Hz
COSMOS_DT = 0.01               # s
COSMOS_SAMPLES = 50


def knet() -> bytes:
    q = KNET_NUMERATOR / KNET_DENOMINATOR
    counts = []
    for i in range(KNET_SAMPLES):
        t = i / KNET_RATE
        a = KNET_AMPLITUDE * math.sin(2.0 * math.pi * KNET_FREQUENCY * t)
        counts.append(KNET_OFFSET + int(round(a / q)))
    # NIED prints the peak after removing the mean of the record.
    mean = sum(counts) / len(counts)
    peak = max(abs(c - mean) for c in counts) * q
    header = [
        ("Origin Time", "2000/01/01 00:00:00"),
        ("Lat.", "0.0"),
        ("Long.", "0.0"),
        ("Depth. (km)", "0"),
        ("Mag.", "0.0"),
        ("Station Code", "SYN000"),
        ("Station Lat.", "0.0000"),
        ("Station Long.", "0.0000"),
        ("Station Height(m)", "0"),
        ("Record Time", "2000/01/01 00:00:00"),
        ("Sampling Freq(Hz)", f"{KNET_RATE}Hz"),
        ("Duration Time(s)", "1"),
        ("Dir.", "E-W"),
        ("Scale Factor", f"{KNET_NUMERATOR}(gal)/{KNET_DENOMINATOR}"),
        ("Max. Acc. (gal)", f"{peak:.3f}"),
        ("Last Correction", "2000/01/01 00:00:00"),
        ("Memo.", ""),
    ]
    text = "".join(f"{key:<18}{value}\r\n" for key, value in header)
    for start in range(0, len(counts), 8):
        text += "".join(f"{c:8d} " for c in counts[start:start + 8]) + "\n"
    return text.encode("ascii")


def eight_f10(values: list[float]) -> list[str]:
    return ["".join(f"{v:10.3f}" for v in values[s:s + 8]) for s in range(0, len(values), 8)]


def cosmos() -> bytes:
    n = COSMOS_SAMPLES
    w = 2.0 * math.pi * COSMOS_FREQUENCY
    t = [i * COSMOS_DT for i in range(n)]
    acc = [COSMOS_AMPLITUDE * math.sin(w * ti) for ti in t]
    vel = [COSMOS_AMPLITUDE / w * (1.0 - math.cos(w * ti)) for ti in t]
    dis = [COSMOS_AMPLITUDE / w * (ti - math.sin(w * ti) / w) for ti in t]
    peak_index = max(range(n), key=lambda i: abs(acc[i]))
    lines = [
        "CORRECTED ACCELEROGRAM                              CHAN 1",
        "SYNTHETIC RECORD, NOT A RECORDED GROUND MOTION",
        "SINE OF 250 CM/SEC/SEC AT 5 HZ",
        "01/01/2000 0:00:00 (GMT)                (ORIGIN: 01/01/2000 0:00:00 GMT)",
        "STATION NO.          0.000N    0.000E",
        "CHAN  1:  EW",
        f"                        RECORD LENGTH ={t[-1]:7.3f} SEC",
        f" {n} POINTS OF INSTRUMENT- AND BASELINE-CORRECTED ACCEL, VELOC, AND DISPL DATA",
        f"AT EQUALLY-SPACED INTERVALS OF {COSMOS_DT:7.3f}  SEC.",
        f"PEAK ACCELERATION = {abs(acc[peak_index]):9.3f}    CM/SEC/SEC  AT "
        f"{t[peak_index]:8.3f}   SEC.",
        "".join(f"{v:5d}" for v in [1, 1, 1, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        "".join(f"{v:5d}" for v in [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, n, 10, 13, 30, 0]),
        *eight_f10([0.0, 0.7, t[-1], 0.0, 0.1, 1.0, 0.0, 0.0]),
        f"{n} POINTS OF ACCEL DATA EQUALLY SPACED AT {COSMOS_DT:5.3f} SEC.  (UNITS: CM/SEC/SEC)",
        *eight_f10(acc),
        f"{n} POINTS OF VELOC DATA EQUALLY SPACED AT {COSMOS_DT:5.3f} SEC.  (UNITS: CM/SEC)",
        *eight_f10(vel),
        f"{n} POINTS OF DISPL DATA EQUALLY SPACED AT {COSMOS_DT:5.3f} SEC.  (UNITS: CM)",
        *eight_f10(dis),
        "END OF DATA FOR CHANNEL  1",
    ]
    return "".join(line + "\r\n" for line in lines).encode("ascii")


def main() -> None:
    for name, content in (("knet_sine.EW", knet()), ("cosmos_sine.v2", cosmos())):
        path = HERE / name
        path.write_bytes(content)
        print(f"{name}  {len(content)} bytes  sha256 {hashlib.sha256(content).hexdigest()}")


if __name__ == "__main__":
    main()
