"""Common expressions used by the sound renderer and the chalk writer."""

import ast
import operator
import wave

import numpy as np
from numpy import cos, exp, pi, sin, tanh

R = 44100
L = 30 * R
# The same expressions are executed on arrays and typeset in the video.
laws = {
    "clock": "t = n / F_s",
    "speed": "ω = 2 * π * f",
    "angle": "θ = ω * t + φ",
    "tone": "y = A * cos(θ)",
    "window": "w = cos(π * n / N)",
    "weight": "h = 2 * H / N",
    "sum": "S = h * w * w * Y",
    "side": "s = a + b",
    "detail": "d = u + v",
    "mix": "m = r + d",
    "gain": "g = G * E",
    "left": "x = g * (m + s)",
    "right": "z = g * (m - s)",
    "reeds": "y = sin(φ) + h * sin(2 * φ)",
    "breath": "u = y + 0.052 * sin(3 * φ)",
    "low": "b = sin(φ) + 0.065 * sin(2 * φ)",
    "bass": "z = b + 0.086 * sin(3 * φ)",
    "kick": "y = tanh(1.62 * sin(θ))",
    "drum": "D = exp(-17 * t)",
    "chords": "y = sin(φ) + 0.18 * sin(2 * φ)",
    "notes": "S = m + b + d + a",
    "sat": "v = tanh(0.921 * S)",
    "result": "x = 0.91 * v * E",
}
# Both labels and numbers come from the same expressions. The syntax is
# restricted to arithmetic and a few NumPy functions.
ops = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
functions = {"cos": cos, "sin": sin, "exp": exp, "tanh": tanh}
terms = {k: ast.parse(v.split(" = ")[1], mode="eval").body for k, v in laws.items()}


def law(key, **args):
    args.update(π=pi, F_s=R)

    def calc(node):
        if isinstance(node, ast.Name):
            return args[node.id]
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -calc(node.operand)
        if isinstance(node, ast.BinOp):
            return ops[type(node.op)](calc(node.left), calc(node.right))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and len(node.args) == 1
            and not node.keywords
        ):
            return functions[node.func.id](calc(node.args[0]))
        raise ValueError(f"Unsupported expression in {key}")

    return calc(terms[key])


def label(key):
    v = (
        laws[key]
        .replace(" * ", "·")
        .replace("2·π", "2π")
        .replace("·φ", "φ")
        .replace("·sin", " sin")
        .replace("·cos", " cos")
        .replace("·v", "v")
    )
    return v.replace(" - ", " − ").replace("exp(-17·t)", "e^−^1^7^t").replace(".", ",")


def wavefile(name, v):
    assert v.shape == (L, 2) and np.max(abs(v)) < 1 and np.isfinite(v).all()
    q = np.rint(v * (2**23 - 1)).astype("<i4")
    with wave.open(name + ".wav", "wb") as w:
        w.setparams((2, 3, R, L, "NONE", "NONE"))
        w.writeframes(q.view("u1").reshape(-1, 4)[:, :3].tobytes())


def make():
    model = np.load("parameters.npz", allow_pickle=False)

    def bank(key, N, H):
        f = model[key + "_hz"].astype(float) * (R / 8192)
        A = model[key + "_amp"].astype(float)
        phi = model[key + "_angle"].astype(float) * (pi / 32767)
        n = np.arange(-N // 2, N // 2)
        t = law("clock", n=n)
        h = law("weight", H=H, N=N)
        w = law("window", n=n, N=N)
        dest = np.zeros(L + 2 * N)
        for k in range(0, len(f), 32):
            part = slice(k, k + 32)
            speed = law("speed", f=f[part, :, None])
            angle = law("angle", ω=speed, t=t, φ=phi[part, :, None])
            tone = law("tone", A=A[part, :, None], θ=angle)
            total = law("sum", h=h, w=w, Y=tone.sum(axis=1))
            for j, block in enumerate(total):
                start = (k + j) * H
                dest[start : start + N] += block
        print(key, len(f), A.shape[1], flush=True)
        return dest[N : N + L]

    r = bank("main", 2048, 512)
    u = bank("details", 512, 256)
    v = bank("high", 128, 64)
    a = bank("width", 1024, 512)
    b = bank("air", 512, 256)
    s = law("side", a=a, b=b)
    d = law("detail", u=u, v=v)
    m = law("mix", r=r, d=d)
    E = np.ones(L)
    for size, step in [(1764, 1), (15435, -1)]:
        E[::step][:size] = sin(np.linspace(0, pi / 2, size)) ** 2
    G = 0.755 / np.max((abs(m) + abs(s)) * E)
    g = law("gain", G=G, E=E)
    x = law("left", g=g, m=m, s=s)
    z = law("right", g=g, m=m, s=s)
    wavefile("Calculated", np.stack([x, z], axis=1))
    np.savez(
        "Calculated-data.npz",
        **{
            k: t.astype("f")
            for k, t in {
                "x": x,
                "z": z,
                "g": g,
                "E": E,
                "a": a,
                "b": b,
                "s": s,
                "u": u,
                "v": v,
                "d": d,
                "r": r,
                "m": m,
            }.items()
        },
    )


if __name__ == "__main__":
    make()
