"""No audio reader or FFT. Input: a short numerical score. Output: mathematical instruments."""

import json
from pathlib import Path

import numpy as np
from numpy import exp, pi, sin, tanh

from synthesis import law, wavefile

R = 44100
L = 30 * R
score = json.loads(Path("score.json").read_text(encoding="utf-8"))
curves = json.loads(Path("curves.json").read_text(encoding="utf-8"))
rng = np.random.default_rng(841)
flute, bass, drum, chord = np.zeros((4, L, 2))
side = np.ones(L)
pitches = np.zeros((2, L))
envfreq = np.zeros(L)


def time(d):
    return np.arange(round(d * R)) / R


def noise(t):
    return rng.normal(size=len(t))


def env(t, attack, end, release):
    return (1 - exp(-t / attack)) * exp(-np.maximum(t - end, 0) / release)


def put(track, on, s, pan=0):
    i = round(on * R)
    if i >= L:
        return
    o = max(-i, 0)
    duration = min(len(s) - o, L - max(0, i))
    if duration > 0:
        track[i + o : i + o + duration] += s[o : o + duration, None] * np.sqrt([1 - pan, 1 + pan])


def pitch(k, on, d, f):
    i = max(0, round(on * R))
    j = min(L, round((on + d) * R))
    if j > i:
        pitches[k, i:j] = f


def band(t):
    z = noise(t)
    return (z[0 : len(t)] + np.roll(z, 1) - np.roll(z, 3) - np.roll(z, 4)) * 0.5


# Real-valued oscillators for every note. Local time starts at the note onset.
for bar in range(-1, 4):
    offset = 4 + 6.4 * bar
    for n, d, f, vel in score["lead"]:
        on = offset + 0.1 * n
        if on >= 29.62:
            continue
        length = 0.1 * d
        t = time(length + 0.39)
        cc = np.array(curves[str(n)])
        p = 0.025 + 0.05 * np.arange(len(cc))
        bend, pressure, harmonic = [np.interp(t, p, col) for col in cc.T]
        phase = (
            2 * pi * (f * t + np.cumsum(bend) / R)
            + 0.34 * sin(2 * pi * 5.35 * t) * (1 - exp(-8 * t))
            - 0.90 * (1 - exp(-70 * t))
        )
        wavelet = law("breath", y=law("reeds", φ=phase, h=harmonic), φ=phase)
        breath = band(t) * (0.025 + 0.128 * exp(-t * 58))
        envelope = (
            env(t, 0.018, length - 0.019, 0.055)
            * (0.87 + 0.13 * exp(-4 * t))
            * (1 + 0.055 * sin(t * 29))
        )
        volume = 0.061 * (vel / 0.04) ** 0.73 * (0.48 + 0.52 * pressure)
        put(flute, on, volume * envelope * (wavelet + breath), 0.035)
        pitch(0, on, length, f)
    if bar >= 0:
        for n, d, f, vel in score["bass" + str(bar)]:
            on = offset + n * 0.1
            length = 0.1 * d
            t = time(length)
            g = f + (0.40 if f < 40 else 0.0)
            phase = 2 * pi * (g * t + 2.1 * (1 - exp(-38 * t)) + 0.30 * (1 - exp(-8 * t)))
            z = law("bass", b=law("low", φ=phase), φ=phase)
            decay = exp(-0.71 * t) * (1 - exp(-t / 0.004)) * np.minimum(1, (length - t) / 0.018)
            put(bass, on, 0.762 * (vel / 3.1) ** 0.28 * decay * z)
            pitch(1, on, length, g)
            t = time(0.29)
            angle = 2 * pi * (48 * t + 4 * (1 - exp(-38 * t)))
            attack = 1 - exp(-t / 0.0005)
            put(
                drum,
                on,
                0.83
                * attack
                * law("drum", t=t)
                * (law("kick", θ=angle) + 0.085 * band(t) * exp(-315 * t)),
            )
            i = round(on * R)
            side[i : i + len(t)] = 1 - 0.91 * exp(-27 * t)
            envfreq[i : i + len(t)] = 48 + 152 * exp(-38 * t)
        for n, v in score["snare"]:
            t = time(0.35)
            click = sum((t >= dt) * exp(-103 * np.maximum(t - dt, 0)) for dt in (0, 0.009, 0.017))
            dry = 0.14 * band(t) * (click + 0.46 * exp(-21 * t)) + 0.083 * sin(
                2 * pi * 186 * t
            ) * exp(-24 * t)
            put(drum, offset + n * 0.1, dry * v, -0.023)
        for n, v in score["hat"]:
            t = time(0.113)
            z = noise(t)
            bright = (z - np.roll(z, 2) + 0.4 * np.roll(z, 4) - 0.4 * np.roll(z, 6)) * 0.64
            put(
                drum,
                offset + 0.1 * n,
                (0.026 + 0.054 * v) * bright * exp(-50 * t),
                0.32 * sin(n * 1.6),
            )
    if bar >= -1:
        for n, d, f, v in score["strings"]:
            t = time(0.1 * d + 0.75)
            a = (
                (0.044 if bar < 0 else 0.021)
                * (v / 0.04) ** 0.71
                * env(t, 0.046, d * 0.1 - 0.030, 0.108)
                * (0.89 + 0.20 * sin(2 * pi * 2.5 * t))
            )
            for sign in [-1, 1]:
                phase = 2 * pi * f * t * (1 + sign * 0.0012)
                put(chord, offset + 0.1 * n, a * law("chords", φ=phase) * 0.61, sign * 0.61)
# Very short reflections and stereo delay, from the generated flute only.
dry = flute.copy()
for j, delay in enumerate([0.019, 0.031, 0.047, 0.079, 0.3, 0.6, 0.9]):
    n = round(delay * R)
    flute[n:] += (
        dry[:-n, ::-1]
        * np.array([0.083, 0.068, 0.055, 0.031, 0.204, 0.086, 0.039])[j]
        * ([1, 0.52] if j % 2 else [0.52, 1])
    )
bass *= side[:, None]
levels = np.linspace(0, 1, L)
fade = np.clip((30 - levels * 30) / 0.60, 0, 1) ** 1.45 * np.clip(levels * 30 / 0.085, 0, 1)
s = law("notes", m=flute, b=bass, d=drum, a=chord)
x = law("result", v=law("sat", S=s), E=fade[:, None])
assert np.isfinite(x).all()
wavefile("Notes", x)
np.savez(
    "Notes-data.npz",
    **{
        k: y.astype("f")
        for k, y in {
            "x": x[:, 0],
            "z": x[:, 1],
            "m": flute[:, 0],
            "b": bass[:, 0],
            "d": drum[:, 0],
            "a": chord[:, 0],
            "S": s[:, 0],
            "v": tanh(0.921 * s[:, 0]),
            "E": fade,
        }.items()
    },
)
