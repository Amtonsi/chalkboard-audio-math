import json
import subprocess
import sys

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
            "42",
            "-ac",
            "1",
            "-ar",
            "22050",
            "-f",
            "f32le",
            "-",
        ]
    ),
    "<f4",
)
R = 22050


def fft(t, d=0.136):
    n = round(d * R)
    x = a[round(t * R) - n // 2 : round(t * R) - n // 2 + n]
    return abs(np.fft.rfft(np.hanning(n) * x, 16384)) * 4 / n


f = np.fft.rfftfreq(16384, 1 / R)


def top(s, lo, hi, n=4):
    ix = np.where((s > np.roll(s, 1)) & (s >= np.roll(s, -1)) & (f > lo) & (f < hi))[0]
    return sorted(ix, key=lambda i: -s[i])[:n]


# The boundaries were marked from recurring peaks in the reference track.
z = np.array(
    [
        np.median([fft(12.906 + i * 0.1 + j * 6.4, 0.105) for j in range(4)], axis=0)
        for i in range(64)
    ]
)
score = {}


def measure(mat, regions):
    out = []
    for i, end, lo, hi in regions:
        w = (f >= lo) & (f <= hi)
        q = mat[i:end, w]
        pitch = f[w][q.argmax(1)]
        val = np.median(pitch)
        strength = np.median(q.max(1))
        if strength <= 0.002:
            raise ValueError(
                "No note found in the expected band. The notes mode needs the matching source mix."
            )
        out.append([i, end - i, round(float(val), 2), round(float(strength), 4)])
    return out


score["lead"] = measure(
    z,
    [
        (0, 8, 582, 623),
        (8, 9, 730, 789),
        (9, 12, 875, 930),
        (13, 28, 777, 825),
        (28, 31, 875, 935),
        (31, 33, 697, 736),
        (33, 37, 653, 690),
        (37, 38, 580, 621),
        (38, 39, 653, 690),
        (39, 41, 579, 620),
        (41, 44, 510, 550),
        (44, 56, 575, 618),
        (56, 60, 575, 618),
    ],
)
early = np.array([fft(0.105 + i * 0.1) for i in range(64)])
score["strings"] = measure(
    early,
    [
        (start, end, lo, hi)
        for start, end, bands in [
            (0, 16, [(141, 158), (213, 233), (292, 313)]),
            (16, 32, [(170, 185), (230, 247), (382, 410)]),
            (32, 46, [(215, 233), (255, 278), (321, 348)]),
            (46, 64, [(138, 159), (217, 234), (285, 315)]),
        ]
        for lo, hi in bands
    ],
)
# Infer bass attacks and pitches from the band below 75 Hz.
for j in range(4):
    v = np.array([fft(12.905 + j * 6.4 + i * 0.1, 0.106) for i in range(64)])
    energy = np.linalg.norm(v[:, (f > 20) & (f < 72)], axis=1)
    ix = [0] + [
        i
        for i in range(2, 63)
        if energy[i] > energy[i - 1] * 1.28 and energy[i] > energy.max() * 0.52
    ]
    notes = []
    for a1, b1 in zip(ix, ix[1:] + [64]):
        s = fft(12.85 + j * 6.4 + a1 * 0.1 + min(0.30, (b1 - a1) * 0.062), 0.27)
        pitch = f[top(s, 24, 74, 1)[0]]
        notes.append([a1, b1 - a1, round(float(pitch), 2), round(float(energy[a1]), 2)])
    score["bass" + str(j)] = notes


def attacks(low, high, thresh):
    e = np.linalg.norm(z[:, (f > low) & (f < high)], axis=1)
    return [[i, round(float(v / e.max()), 2)] for i, v in enumerate(e) if v >= max(e) * thresh]


score["snare"] = attacks(3500, 6300, 0.64)
score["hat"] = attacks(9000, 11000, 0.135)

with open("score.json", "w") as o:
    json.dump(score, o)
