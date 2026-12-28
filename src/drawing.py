import cv2 as cv
import numpy as np
from numpy import cos, pi, sin

from pen import g, path, shape, width

cv.setNumThreads(3)
W, H = 4680, 2048
rand = np.random.default_rng(7049)
g.update(
    {
        "μ": (8, "0,13 1,5 1,9 3,10 6,5 6,10 8,9"),
        "z": (7, "0,5 3,4 6,4 3,7 0,10 3,9 7,10"),
        "α": (8, "7,4 4,9 1,10 0,8 1,5 3,4 5,6 6,10 8,9"),
        "β": (8, "0,13 1,3 3,0 6,0 7,2 6,4 3,5 6,5 7,8 5,10 2,9"),
        "ω": (10, "2,4 0,8 1,10 3,10 5,7 5,5 5,8 6,10 8,10 10,7 9,4"),
        "T": (8, "0,0 4,0 8,0;4,0 4,10"),
        "τ": (7, "0,5 2,4 7,4;4,4 3,9 5,10"),
        "j": (4, "3,4 3,10 2,13 0,13;3,1 3.1,1.2"),
        "u": (7, "1,4 0,9 2,10 5,7 6,4 5,10 7,9"),
        "L": (7, "1,0 0,10 4,10 7,10"),
        "R": (8, "0,10 1,1 5,0 7,2 6,4 1,5 4,6 7,10"),
        "H": (9, "1,0 0,10;1,5 7,5;8,0 7,10"),
        "M": (11, "0,10 1,0 5,6 9,0 10,10"),
        "p": (7, "1,4 0,13 2,6 4,4 7,5 6,8 3,10 1,9"),
        "B": (8, "0,10 1,1 5,0 7,2 6,4 1,5 6,5 7,8 5,10 0,10"),
        "∞": (11, "5,6 2,3 0,4 0,7 2,9 5,6 8,3 10,4 10,7 8,9 5,6"),
        "∫": (6, "6,-2 5,-3 4,-2 3,4 2,10 1,13 0,13 -1,12"),
        "Y": (9, "0,0 4,5 8,0;4,5 4,10"),
        "G": (9, "8,2 6,0 2,1 0,6 1,9 5,10 8,8 8,5 5,5"),
        "D": (9, "1,0 1,10;0,0 5,0 8,3 8,7 5,10 0,10"),
        "≥": (7, "1,2 6,5 1,8;0,10 6,10"),
        "≤": (7, "5,2 0,5 5,8;0,10 6,10"),
        "→": (10, "0,6 9,6;6,3 9,6 6,9"),
        "±": (8, "0,5 7,5;3.5,1.5 3.5,8;0,10 7,10"),
    }
)


def field(w, h, v):
    return cv.resize(rand.normal(0, v, (h, w)).astype("f"), (W, H), interpolation=cv.INTER_CUBIC)


# Single slate texture in world coordinates
y, x = np.ogrid[:H, :W]
slate = (17 + 6 * np.cos(x / 590 + y / 1260) ** 2 + 3 * np.exp(-(((y - 390) / 730) ** 2))).astype(
    "f"
)
for w, h, v in [(8, 7, 1.9), (24, 26, 1.4), (90, 72, 0.8), (W, H, 2.7), (18, H, 0.52)]:
    slate += field(w, h, v)
smear = np.zeros((H, W), np.uint8)
for j in range(115):
    cx, cy = rand.integers(-170, W + 150), rand.integers(0, H)
    for a in range(41):
        cv.ellipse(
            smear,
            (int(cx + rand.normal(0, 14)), int(cy + 395 + rand.normal(0, 37))),
            (int(rand.uniform(360, 590)), 416),
            float(rand.uniform(-10, 10)),
            211,
            316,
            int(rand.uniform(28, 156)),
            int(rand.uniform(1, 9)),
            cv.LINE_AA,
        )
slate += 0.045 * cv.GaussianBlur(smear, (15, 15), 4.5)
grain = np.clip(
    0.90
    + field(W, H, 0.185)
    + field(W // 2, H // 2, 0.10)
    + field(460, 140, 0.053)
    + field(150, H, 0.045),
    0.025,
    1.0,
)
ink = np.zeros((H, W), np.uint8)
count = 0
tracks = []
letters = []


def stroke(dest, pts, shade=200, weight=2):
    a = np.asarray(pts)
    if len(a) < 30:
        a = path(a)
    a = a + rand.normal(0, 0.415, a.shape)
    letters.append((a, shade, weight))


def layout(msg, h):
    glyphs = []
    s = 0
    sub = None
    for c in msg:
        if c in "_^":
            sub = c
            continue
        scale = 0.6 if sub else 1
        dy = h * (0.23 if sub == "_" else -0.61 if sub == "^" else 0)
        glyphs.append((c, h * scale, dy, s))
        s += width(c, h * scale)
        sub = None
    return glyphs, s


def text(dest, mid, y, msg, h, maxw, shade=243, tilt=0):
    if not msg:
        return 0
    h = min(h, maxw / layout(msg, 1)[1])
    glyphs, length = layout(msg, h)
    y0 = y + 0.31 * h
    for c, sz, dy, dx in glyphs:
        left = mid - length * 0.5 + dx
        base = y0 + dy + rand.uniform(-0.87, 0.87) + tilt * (left - mid)
        skew = rand.uniform(0.125, 0.25)
        size = sz * rand.uniform(0.971, 1.028)
        for p in shape(c):
            q = np.stack(
                (
                    left + (p[:, 0] + (10 - p[:, 1]) * skew) * size * 0.1,
                    base + (p[:, 1] - 10) * size * 0.1,
                ),
                1,
            )
            weight = max(2, round(size * 0.080))
            stroke(dest, q, shade, weight)
    return length


def graph(img, x, y, w, h, kind):
    L = x - w * 0.46
    R = x + w * 0.46

    def line(p, c=144, b=2):
        stroke(img, p, c, b)

    if isinstance(kind, np.ndarray):
        for i in range(7):
            xx = L + (R - L) * i / 6
            line([(xx, y - h * 0.40), (xx, y + h * 0.40)], 50, 1)
        line([(L - 6, y), (R + 6, y)], 147)
        line([(L, y - 0.43 * h), (L, y + 0.43 * h)], 148)
        line([(R - 8, y - 6), (R + 6, y), (R - 8, y + 6)], 165)
        yy = y - h * 0.345 * kind / max(abs(kind).max(), 1e-8)
        line(np.stack((np.linspace(L, R, len(yy)), yy), 1), 244, 3)
        return
    if kind == "circle":
        r = h * 0.405
        ox = x - 38
        a = np.linspace(0, 2 * pi, 430)
        phi = 1.01
        line(np.stack((ox + r * cos(a), y + r * sin(a)), 1), 205, 2)
        line([(ox, y - h * 0.49), (ox, y + h * 0.49)], 150)
        line([(L, y), (R, y)], 140)
        xx, yy = ox + r * cos(phi), y - r * sin(phi)
        line([(ox, y), (xx, yy)], 253, 3)
        line([(xx, yy), (xx, y)], 198)
        line([(xx - 9, y), (xx - 9, y - 9), (xx, y - 9)], 172, 1)
        a = np.linspace(0, phi, 41)
        line(np.stack((ox + 30 * cos(a), y - 30 * sin(a)), 1), 216)
        text(img, ox + 38, y - 16, "θ", 21, 28)
        text(img, xx + 94, yy + 22, "sin θ", 23, 110)
        text(img, xx + 85, y + 27, "cos θ", 23, 103)
        line([(xx, yy), (xx + 1, yy + 1)], 244, 6)
        return
    u = np.linspace(0, 1, int(w))
    xx = L + (R - L) * u
    ey = y + h * 0.22 if kind in ["peak", "window", "exp", "bars"] else y
    for t in np.linspace(L, R, 9):
        line([(t, y - h * 0.39), (t, y + h * 0.39)], 51, 1)
    line([(L - 4, ey), (R + 5, ey)], 160)
    line([(R - 6, ey - 5), (R + 5, ey), (R - 6, ey + 5)], 180)
    line([(L, y - h * 0.42), (L, y + h * 0.42)], 158)
    if kind == "bars":
        for i in range(1, 19):
            a = 1 / (i**0.7) * (0.94 + 0.18 * sin(i))
            xx = L + (R - L) * i / 19
            line([(xx, ey), (xx, ey - h * 0.55 * a)], 225, 3)
            line([(xx, ey - h * 0.55 * a), (xx + 1, ey - h * 0.55 * a)], 226, 5)
        return
    if kind == "phase":
        xx = x + w * 0.28 * sin(2 * pi * u * 3 + 0.56)
        line(np.stack((xx, y + h * 0.40 * sin(2 * pi * u * 2)), 1), 217, 2)
        return
    z = {
        "sin": sin(2 * pi * 2.25 * u),
        "sum": sin(4 * pi * u) + 0.25 * sin(12 * pi * u) + 0.13 * cos(22 * pi * u),
        "exp": 1.68 * np.exp(-4 * u),
        "window": 1.7 * sin(pi * u) ** 2,
        "am": sin(25 * pi * u) * cos(2 * pi * u),
        "decay": sin(2 * pi * (6 * u + 1.6 * (1 - np.exp(-6 * u)))) * np.exp(-2.7 * u),
        "chirp": sin(2 * pi * (2 * u + 6 * u * u)),
        "peak": 1.76 * np.sinc(7 * (u - 0.50)) ** 2,
        "beat": (sin(16 * pi * u) + sin(20 * pi * u)) * 0.5,
        "sinc": np.sinc(11 * (u - 0.5)),
        "cos": cos(2 * pi * 2.25 * u),
    }[kind]

    def curve(v, c, b):
        line(np.stack((xx, ey - v * h * 0.31), 1), c, b)

    if kind in ("am", "decay"):
        env = cos(2 * pi * u) if kind == "am" else np.exp(-2.7 * u)
        curve(env, 109, 1)
        curve(-env, 109, 1)
    if kind == "cos":
        curve(sin(2 * pi * 2.25 * u), 119, 2)
    if kind == "sum":
        curve(sin(4 * pi * u), 106, 1)
    curve(z, 245, 2 if kind in ["am", "chirp", "beat"] else 3)


def stack(left, right, top, bot, items):
    global count, letters
    w = right - left
    image = np.zeros((bot - top, w), np.uint8)
    mid = w * 0.5
    size = [
        float(a[1:])
        if isinstance(a, str) and a.startswith("/")
        else (
            2.24
            if a.startswith("@")
            else (1.58 if a.startswith("#") else 1.05 if a[0] in "!*" else 0.95)
        )
        for a in items
    ]
    gap = (bot - top) / sum(size)
    start = 0
    entries = []
    for a, factor in zip(items, size):
        letters = []
        entries.append((a, letters))
        h = gap * factor
        cy = start + h / 2
        start += h
        j = rand.uniform(-0.025, 0.025)
        if a.startswith("/"):
            continue
        if a.startswith("@"):
            graph(image, mid, cy, w * 0.92, h * 0.97, plots.get(a[1:], a[1:]))
            continue
        count += 1
        if a.startswith("#"):
            lefttxt, up, dn = a[1:].split(";")
            sh = min(
                36,
                h * 0.245,
                (w - 60) / (layout(lefttxt, 1)[1] + max(layout(up, 1)[1], layout(dn, 1)[1]) + 0.8),
            )
            sw = layout(lefttxt, sh)[1]
            dw = max(layout(up, sh)[1], layout(dn, sh)[1]) + 22
            x0 = mid - (sw + dw) / 2
            text(image, x0 + sw / 2, cy, lefttxt, sh, sw)
            xx = x0 + sw + dw / 2 + 8
            text(image, xx, cy - sh * 0.91, up, sh, dw)
            text(image, xx, cy + sh * 0.85, dn, sh, dw)
            stroke(image, [(xx - dw / 2, cy), (xx, cy - 1), (xx + dw / 2, cy - 2)], 228, 2)
            continue
        flag = a[0] if a[0] in "!*~" else ""
        msg = a[1:] if flag else a
        hs = min(h * 0.52, 43 if flag == "!" else 37 if flag == "*" else 30 if flag == "~" else 34)
        mx = mid + rand.uniform(-12, 12)
        wid = text(image, mx, cy, msg, hs, w - 66, 252 if flag else int(rand.uniform(202, 249)), j)
        x0 = mx - wid * 0.5 - 12
        x1 = mx + wid * 0.5 + 13
        yy = cy + h * 0.36
        if flag == "!":
            stroke(
                image,
                [(x0, yy), (mx, yy - 3), (x1, yy - 5), (x1 - 42, yy - 2), (mx + 15, yy + 2)],
                207,
                2,
            )
        if flag == "*":
            y0 = cy - h * 0.43
            y1 = cy + h * 0.42
            stroke(
                image,
                [
                    (mx - 28, y0),
                    (x0 + 9, y0 - 2),
                    (x0, y0 + 5),
                    (x0, y1 - 9),
                    (x0 + 9, y1),
                    (x1 - 6, y1 - 2),
                    (x1, y1 - 8),
                    (x1, y0 + 5),
                    (x1 - 6, y0),
                    (mx - 51, y0 - 1),
                ],
                196,
                2,
            )
    angle = rand.uniform(-1.45, 1.45)
    transform = cv.getRotationMatrix2D((mid, (bot - top) / 2), angle, 1)
    transform[:, 2] += [left, top]
    tracks.append(
        [
            (
                a,
                [
                    (pts @ transform[:, :2].T + transform[:, 2], shade, weight)
                    for pts, shade, weight in curves
                ],
            )
            for a, curves in entries
        ]
    )


plots = {}
