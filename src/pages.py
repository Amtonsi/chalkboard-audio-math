import numpy as np
from numpy import pi

import drawing as d
from synthesis import R, law
from synthesis import label as eq


def fmt(x, n=4):
    return f"{float(x):.{n}f}".replace(".", ",").replace("-", "−")


def build(name):
    notes = name == "Notes"
    v = dict(np.load(name + "-data.npz"))
    sig = v["x"]
    t = [0.40, 3.8, 7.55, 11.25, 15.0, 18.75, 22.45, 26.2, 29.60]
    idx = np.rint(np.array(t) * R).astype(int)
    d.tracks.clear()
    d.plots.clear()
    d.count = 0

    def val(i, key, n=4):
        return key + " ≈ " + fmt(v[key][idx[i]], n)

    def time(i):
        return "t = " + fmt(t[i], 2) + " c"

    def plot(i, key, step=3):
        dn = key + str(i)
        d.plots[dn] = v[key][idx[i] + np.arange(-214, 215) * step]
        return "@" + dn

    def axis(i):
        return "n = " + str(idx[i])

    def boxed(i):
        return "*" + val(i, "x", 5)

    basics = [
        [
            "!" + eq("speed"),
            "θ = ω t + φ",
            "@circle",
            "cos^2 θ + sin^2 θ = 1",
            "#T =;2π;ω",
            "*f = 1 / T",
        ],
        ["F_s = 44 100 Гц", eq("clock"), "#Δt =;1;F_s", "*Δt ≈ 22,68 μs", "@cos", "n = 0, 1, 2, 3"],
    ]
    if notes:
        top = basics + [
            [
                "!φ = 2π f t + v(t)",
                eq("reeds"),
                eq("breath"),
                plot(2, "m", 1),
                "h = h(t)",
                time(2),
                "*" + val(2, "m"),
            ],
            [
                "!f = 36,74 Гц",
                "ω ≈ 230,84",
                eq("low"),
                eq("bass"),
                plot(3, "b", 6),
                time(3),
                "*" + val(3, "b"),
            ],
            [
                "!f(t) = 48 + 152 e^−^3^8^t",
                "f(0) = 200 Гц",
                "θ = 2π ∫ f(t) dt",
                eq("kick"),
                eq("drum"),
                "@decay",
                "t ≥ 0",
            ],
            [
                "φ_k = 2π f_k t",
                "!" + eq("chords"),
                "a = Σ A_k y_k",
                plot(5, "a", 1),
                time(5),
                "*" + val(5, "a"),
                "~k = 1, 2, 3",
            ],
            [
                "!E = e^−^α^t",
                "E(0) = 1",
                "@exp",
                "E(τ) = 1 / e",
                "τ = 1 / α",
                "y = E sin θ",
                "@decay",
            ],
            [
                "!" + eq("notes"),
                time(7),
                val(7, "m"),
                val(7, "b"),
                val(7, "d"),
                val(7, "a"),
                plot(7, "S"),
                "*" + val(7, "S"),
            ],
            [
                "!" + eq("sat"),
                eq("result"),
                plot(8, "x"),
                time(8),
                val(8, "v"),
                val(8, "E"),
                boxed(8),
            ],
        ]
        low = [
            [
                "!y = sin φ",
                "φ = 2π f t",
                "@sin",
                "f T = 1",
                "f = 601,58 Гц",
                "#T =;1;601,58",
                "*T ≈ 1,66 mc",
            ],
            [
                "!m = Σ A_k y_k",
                "y_k = sin(θ_k)",
                plot(1, "m", 1),
                time(1),
                axis(1),
                val(1, "m"),
                val(1, "a"),
                boxed(1),
            ],
            [
                "!S = m + b + d + a",
                val(2, "b"),
                val(2, "d"),
                val(2, "a"),
                plot(2, "S"),
                val(2, "S"),
                boxed(2),
            ],
            [
                "v = 2π·2,1(1−e^−^3^8^t)",
                "u = 2π·0,3(1−e^−^8^t)",
                "!φ = ωt + v + u",
                "E = e^−^0^,^7^1^t",
                plot(3, "x"),
                axis(3),
                boxed(3),
            ],
            ["!d = Σ d_k", time(4), axis(4), plot(4, "d", 2), val(4, "d"), val(4, "S"), boxed(4)],
            [
                "!ω = 2π f",
                "θ = ωt",
                "@beat",
                "x = sin u + sin v",
                "α = (u + v) / 2",
                "β = (u − v) / 2",
                "*x = 2 sin α cos β",
            ],
            [
                time(6),
                axis(6),
                val(6, "m"),
                val(6, "b"),
                val(6, "d"),
                val(6, "a"),
                plot(6, "x"),
                boxed(6),
            ],
            [
                "!v = tanh u",
                "#v =;e^u − e^−^u;e^u + e^−^u",
                "u = 0,921 S",
                "|v| ≤ 1",
                plot(7, "v"),
                val(7, "v"),
                boxed(7),
            ],
            totals(),
        ]
    else:
        p = np.load("parameters.npz")
        for i, j in enumerate(idx):
            b = round((j + 1024) / 512)
            fr = p["main_hz"][b] * float(R / 8192)
            amps = p["main_amp"][b].astype(float)
            phase = p["main_angle"][b] * float(pi / 32767)
            lo, hi = [
                (490, 980),
                (90, 420),
                (20, 90),
                (440, 950),
                (140, 900),
                (20, 90),
                (450, 990),
                (20, 90),
                (420, 980),
            ][i]
            q = np.argmax(amps * ((fr >= lo) & (fr <= hi)))
            f = fr[q]
            phi = phase[q]
            A = amps[q]
            n = j + 1024 - b * 512
            arr = np.arange(-214, 215) * min(4, 434 / max(f, 1)) + n
            angles = law("angle", ω=law("speed", f=f), t=law("clock", n=arr), φ=phi)
            y = law("tone", A=A, θ=angles)
            d.plots["part" + str(i)] = y
            d.plots["amp" + str(i)] = np.array([f, A, phi, n, y[214]])

        def parameters(i):
            f, A, phi, n, y = d.plots["amp" + str(i)]
            return [
                "!" + eq("tone"),
                "f ≈ " + fmt(f, 2) + " Гц",
                "A ≈ " + fmt(A, 5),
                "φ ≈ " + fmt(phi, 3),
                "@part" + str(i),
                "n = " + str(int(n)),
                "*y ≈ " + fmt(y, 5),
            ]

        top = basics + [
            parameters(2),
            [
                "!" + eq("angle"),
                eq("speed"),
                eq("tone"),
                "@part3",
                "a = A cos φ",
                "b = A sin φ",
                "*y = a cos(ωt) − b sin(ωt)",
            ],
            [
                "!N = 2048",
                "H = 512",
                eq("weight"),
                "h = 0,5",
                eq("window"),
                "@window",
                "*" + eq("sum"),
            ],
            [
                "!Y = Σ y_k",
                eq("tone"),
                "@part5",
                "k = 1, 2, 3, ...",
                "K = 80",
                eq("sum"),
                "r = Σ S_i",
            ],
            [
                "!" + eq("detail"),
                "N_1 = 512",
                "N_2 = 128",
                plot(6, "d", 1),
                val(6, "u"),
                val(6, "v"),
                "*" + val(6, "d"),
            ],
            [
                "!" + eq("side"),
                time(7),
                val(7, "a"),
                val(7, "b"),
                plot(7, "s", 2),
                "*" + val(7, "s"),
                eq("right"),
            ],
            [
                "!" + eq("gain"),
                "G ≈ 0,6936",
                "0 ≤ E ≤ 1",
                eq("left"),
                eq("right"),
                plot(8, "x"),
                "*" + val(8, "z"),
            ],
        ]
        low = [
            parameters(0),
            [
                "!" + eq("angle"),
                eq("tone"),
                time(1),
                "@part1",
                "f ≈ " + fmt(d.plots["amp1"][0], 2) + " Гц",
                "A ≈ " + fmt(d.plots["amp1"][1], 5),
                "φ ≈ " + fmt(d.plots["amp1"][2], 3),
            ],
            [
                time(2),
                axis(2),
                eq("mix"),
                val(2, "r"),
                val(2, "d"),
                plot(2, "m"),
                "*" + val(2, "m"),
            ],
            [
                "!" + eq("left"),
                time(3),
                val(3, "m"),
                val(3, "s"),
                val(3, "g"),
                plot(3, "x"),
                boxed(3),
            ],
            [
                "!r = Σ S_i",
                time(4),
                axis(4),
                plot(4, "r", 4),
                val(4, "r"),
                val(4, "d"),
                eq("mix"),
                "*" + val(4, "m"),
            ],
            [
                "!" + eq("right"),
                time(5),
                val(5, "m"),
                val(5, "s"),
                val(5, "g"),
                plot(5, "z"),
                "*" + val(5, "z"),
            ],
            [
                time(6),
                axis(6),
                eq("mix"),
                val(6, "r"),
                val(6, "m"),
                plot(6, "x"),
                eq("left"),
                boxed(6),
            ],
            [
                "!m = r + d",
                val(7, "r"),
                val(7, "d"),
                val(7, "m"),
                eq("left"),
                plot(7, "x"),
                boxed(7),
            ],
            totals(),
        ]
    for level, stacks in enumerate([top, low]):
        for j, items in enumerate(stacks):
            r = d.rand
            a, b = (123, 874) if level == 0 else (1175, 1930)
            d.stack(
                18 + j * 516,
                18 + (j + 1) * 516,
                a + int(r.integers(0, 13)),
                b - int(r.integers(0, 10)),
                items,
            )
    return sig


def totals():
    return [
        "!T = 30 c",
        "F_s = 44 100 Гц",
        "N = T · F_s",
        "*N = 1 323 000",
        "#Δt =;1;44 100",
        "Δt ≈ 22,68 μs",
        "30 · 60 = 1800",
        "1800 · 735 = N",
    ]
