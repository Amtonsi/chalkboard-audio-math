"""Fitting of individual weighted sinusoidal atoms from the supplied audio file."""

import subprocess
import sys
import time

import numpy as np

from synthesis import L, R


def synth(par, n, hop, length, split=False):
    # Entries contain frequencies in Hz, amplitudes and phases at the centre of each window.
    f, a, p = par
    unit = np.arange(-n // 2, n // 2) / R
    win = np.cos(np.pi * unit * R / n) ** 2 / (n / (2 * hop))
    fset, indices = np.unique(f, return_inverse=True)
    indices = indices.reshape(f.shape)
    theta = 2 * np.pi * fset.astype(float)[:, None] * unit
    C = (np.cos(theta) * win).astype("f")
    S = (np.sin(theta) * win).astype("f")
    parts = np.zeros((3 if split else 1, length + 2 * n), float)
    weights = a * np.cos(p)
    shifts = -a * np.sin(p)
    for k in range(0, len(f), 64):
        ix = indices[k : k + 64]
        sample = C[ix] * weights[k : k + 64, :, None] + S[ix] * shifts[k : k + 64, :, None]
        if split:
            group = np.searchsorted([110, 1400], f[k : k + 64])
            layers = [np.einsum("ij,ijk->ik", (group == j).astype("f"), sample) for j in range(3)]
        else:
            layers = [sample.sum(axis=1)]
        for j, frames in enumerate(layers):
            for offset, y in enumerate(frames):
                t = (offset + k) * hop
                parts[j, t : t + n] += y
    return parts[:, n : n + length]


t0 = time.time()


def fit(x, n, hop, voices, oversample, hi):
    # Select the best next oscillator and subtract its predicted projections.
    # An FFT is used here to measure correlations, never to create output audio.
    padded = np.pad(x, (n, n))
    frames = np.lib.stride_tricks.sliding_window_view(padded, n)[::hop]
    size = n * oversample
    window = np.hanning(n + 1)[:-1]
    w = window / window.sum()
    q = np.arange(size // 2 + 1)
    align = np.exp(1j * np.pi * q / oversample)
    gram = (np.fft.rfft(w, size) * align).real
    maxk = int(hi * size / R) + 1
    k = np.arange(maxk)
    kernel = gram[np.minimum(k * 2, size - k * 2)]
    # exact weighted least squares solution of the pair cos, sin
    wc = 2 / (1 + kernel)
    ws = 2 / np.where(k == 0, 1, 1 - kernel)
    wc[0] = 1
    ws[0] = 0
    # Gram matrix is sharply local because the window is smooth.
    radius = 10 * oversample
    delta = np.arange(-radius, radius + 1)
    main = gram[abs(delta)]
    result = np.empty((3, len(frames), voices), dtype="f")
    for j in range(0, len(frames), 160):
        raw = frames[j : j + 160]
        z = (np.fft.rfft(raw * w, size) * align)[:, :maxk]
        M = len(raw)
        row = np.arange(M)
        re = np.pad(z.real, ((0, 0), (radius, radius)))
        im = np.pad(z.imag, ((0, 0), (radius, radius)))
        start = slice(radius, radius + maxk)
        for v in range(voices):
            r = re[:, start]
            b = im[:, start]
            best = np.argmax(r * r * wc + b * b * ws, axis=1)
            rc = r[row, best] * wc[best]
            ic = b[row, best] * ws[best]
            result[0, j : j + M, v] = best * R / size
            result[1, j : j + M, v] = np.hypot(rc, ic)
            result[2, j : j + M, v] = np.arctan2(ic, rc)
            idx = best[:, None] + delta + radius
            re[row[:, None], idx] -= rc[:, None] * 0.5 * main
            im[row[:, None], idx] -= ic[:, None] * 0.5 * main
            low = np.flatnonzero(best <= radius)
            if len(low):
                mx = gram[best[low, None] + np.arange(radius + 1)]
                re[low, radius : 2 * radius + 1] -= 0.5 * rc[low, None] * mx
                im[low, radius : 2 * radius + 1] += 0.5 * ic[low, None] * mx
    return result


def stats(label, x, y):
    print(
        label,
        round(time.time() - t0, 1),
        "seconds",
        round(20 * np.log10(np.linalg.norm(x) / np.linalg.norm(x - y)), 2),
        "dB",
        flush=True,
    )


if __name__ == "__main__":
    buf = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            sys.argv[1],
            "-ss",
            "8.85",
            "-t",
            "30",
            "-map",
            "0:a:0",
            "-ar",
            str(R),
            "-ac",
            "2",
            "-f",
            "f64le",
            "-",
        ]
    )
    if len(buf) != L * 16:
        raise SystemExit("Audio must contain at least 38.85 seconds.")
    x = np.frombuffer(buf, "<f8").reshape(L, 2)
    if not np.max(np.abs(x)) > 0:
        raise SystemExit("Silent source segment.")
    mid = x.mean(axis=1)
    side = (x[:, 0] - x[:, 1]) * 0.5
    p = {}
    p["main"] = fit(mid, 2048, 512, 80, 4, 5400)
    m = synth(p["main"], 2048, 512, L)[0]
    stats("tonal", mid, m)
    p["details"] = fit(mid - m, 512, 256, 42, 2, 18200)
    m += synth(p["details"], 512, 256, L)[0]
    p["high"] = fit(mid - m, 128, 64, 19, 2, 19800)
    m += synth(p["high"], 128, 64, L)[0]
    stats("mono", mid, m)
    p["width"] = fit(side, 1024, 512, 32, 2, 7100)
    s = synth(p["width"], 1024, 512, L)[0]
    p["air"] = fit(side - s, 512, 256, 18, 2, 18200)
    s += synth(p["air"], 512, 256, L)[0]
    stats("stereo", x, np.stack([m + s, m - s], axis=1))
    pack = {}
    for key, (fr, am, ph) in p.items():
        pack[key + "_hz"] = np.rint(fr * (8192 / R)).astype("<u2")
        pack[key + "_amp"] = am.astype("<f2")
        pack[key + "_angle"] = np.rint(ph * (32767 / np.pi)).astype("<i2")
    np.savez_compressed("parameters.npz", **pack)
