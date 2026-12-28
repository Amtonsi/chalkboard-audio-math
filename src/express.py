"""Note controls measured from the supplied song; no audio snippets or phases."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

a = np.frombuffer(
    subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            sys.argv[1],
            "-t",
            "40",
            "-ar",
            "22050",
            "-ac",
            "1",
            "-f",
            "f32le",
            "-",
        ]
    ),
    "<f4",
)


def spectrum(t):
    off = round(t * 22050)
    return abs(np.fft.rfft(a[off - 960 : off + 960] * np.hanning(1920), 16384)) / 480


f = np.fft.rfftfreq(16384, 1 / 22050)
score = json.loads(Path("score.json").read_text(encoding="utf-8"))
curves = {}
for n, d, h, v in score["lead"]:
    curve = []
    for idx in range(d * 2):
        q = np.median(
            [spectrum(12.85 + i * 6.4 + n * 0.1 + idx * 0.05 + 0.025) for i in range(4)], axis=0
        )
        ix = np.where(abs(f - h) < 17)[0]
        k = ix[q[ix].argmax()]
        df = np.clip((f[k] - h), -12, 12)
        first = q[k]
        second = max(q[2 * k - 13 : 2 * k + 14])
        curve.append(
            [
                round(float(df), 1),
                round(float(np.clip(first / v, 0.44, 1.6)), 2),
                round(float(np.clip(second / (first + 0.009), 0.09, 0.67)), 2),
            ]
        )
    curves[str(n)] = curve
Path("curves.json").write_text(json.dumps(curves), encoding="utf-8")
