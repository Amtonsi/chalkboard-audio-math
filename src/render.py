import json
import subprocess
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

import drawing as d
from pages import build

rng = np.random.default_rng(803)


def camera(i):
    t = i / 60
    u = min(t, 30 - t)
    if u <= 3.0:
        x = 0
    elif u < 4.0:
        x = (u - 3) ** 2 * 0.5
    else:
        x = u - 3.5
    x = round(3600 / 23 * x)
    return x if t <= 15 else 3600 - x


def schedule():
    jobs = [[] for _ in range(1800)]
    table = []
    # Time each mark by distance along the pen stroke, including short pen lifts.
    for group, entries in enumerate(d.tracks):
        col = group % 9
        lower = group // 9
        if col == 0:
            start, end = 0.03 * lower, 3.84 + 0.40 * lower
        elif col == 1:
            start, end = 0.08 + 0.1 * lower, 6.12 + 0.24 * lower
        else:
            visible = (18 + 516 * (col + 1) - 1080) / (3600 / 23) + 3.5
            start = visible - 1.36 + 0.19 * lower
            end = min(29.84 - 0.15 * lower, visible + 3.1 + 0.06 * lower)
        # The front line is written while the column enters the picture.
        for row, (name, lines) in enumerate(entries):
            n = len(entries)
            span = end - start
            duration = span * (0.285 if name.startswith("@") else 0.215)
            onset = start + row / (n - 1) * (span - duration)
            if col >= 2 and row == 0:
                duration = max(duration, 1.60)
            if col >= 2 and row == 1:
                onset = max(onset, visible - 0.61)
            if col == 1 and row == 0:
                onset = 0
            if col >= 2:
                onset = max(onset, visible - duration * 0.67)
            lengths = [
                np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] for p, _, _ in lines
            ]
            rate = duration * 60 / sum(a[-1] + 11 for a in lengths)
            current = onset * 60
            table.append([name, round(onset, 3), round(onset + duration, 3)])
            for (pts, colr, width), arc in zip(lines, lengths):
                # Interpolate partial strokes at frame boundaries.
                stop = current + arc[-1] * rate
                for frame in range(int(np.floor(current)), int(np.floor(stop)) + 1):
                    a = max(0, (frame - current) / rate)
                    b = min(arc[-1], (frame + 1 - current) / rate)
                    if b <= a:
                        continue
                    idx = np.flatnonzero((arc > a) & (arc < b))
                    seg = np.r_[a, arc[idx], b]
                    z = np.array([np.interp(seg, arc, q) for q in pts.T]).T
                    target = max(0, min(frame, 1799))
                    while target < 1799 and np.max(z[:, 0]) - camera(target) > 1073:
                        target += 1
                    assert min(z[:, 0]) - camera(target) > 2
                    jobs[target].append(
                        (np.ascontiguousarray(np.rint(4 * z), dtype=np.int32), colr, width)
                    )
                current = stop + rate * 11
    return jobs, table


def run(name):
    signal = build(name)
    jobs, table = schedule()
    Path(name + "-timing.json").write_text(json.dumps(table, ensure_ascii=False), encoding="utf8")
    print(name, d.count, "rows", sum(bool(k) for k in jobs), "frames with strokes", flush=True)
    # Stage all chalk on the same fixed world surface.
    board = np.clip(d.slate, 0, 255).astype("uint8")
    shade = np.clip(d.grain * 240, 0, 255).astype("uint8")
    marks = np.zeros_like(board)
    # Waveform read from the fresh calculation in intervals of exactly 735 samples.
    a = signal.reshape(1800, 735)
    hi = a.max(1)
    lo = a.min(1)
    power = np.sqrt((a * a).mean(1))
    scale = max(abs(signal))

    def clock(i):
        return 260 + round(4160 * i / 1800)

    y = 1017
    for i in range(121):
        x = clock(i * 15)
        h = 96 if i % 4 == 0 else 74
        cv.line(board, (x, y - h), (x, y + h), 52 if i % 4 else 81, 1)
    for h in [-80, -40, 0, 40, 80]:
        cv.line(board, (260, y + h), (4420, y + h), 56 if h else 110, 1)
    d.letters = []
    for i in range(31):
        d.text(marks, clock(i * 60), y + 126, str(i), 22, 60, 205)
    for p, c, w in d.letters:
        cv.polylines(marks, [np.rint(p * 4).astype("i")], False, c, w, cv.LINE_AA, 2)

    def curve(i):
        xx = clock(i)
        x1 = clock(i + 1)
        top = round(86 * (max(0.0, hi[i]) / scale) ** 0.76)
        bot = round(86 * (max(0.0, -lo[i]) / scale) ** 0.76)
        r = round(77 * (power[i] / scale) ** 0.82)
        marks[y - top : y + bot + 1, xx:x1] = int(rng.integers(156, 209))
        marks[y - r : y + r + 1, xx:x1] = 250

    # A fine outline ahead of the beat, bright chalk accumulates behind it.
    for i in range(1800):
        xx = clock(i)
        ht = round(85 * (max(0.0, hi[i]) / scale) ** 0.76)
        board[y - ht : y + ht + 1, xx] = int(rng.integers(50, 94))
    test = "test" in sys.argv
    if not test:
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-s",
            "1080x1920",
            "-r",
            "60",
            "-i",
            "-",
            "-i",
            name + ".wav",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-preset",
            "veryfast",
            "-threads",
            "6",
            "-vf",
            "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-c:a",
            "aac",
            "-b:a",
            "320k",
            "-movflags",
            "+faststart",
            "Writing-" + name + ".mp4",
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i, queue in enumerate(jobs):
        for pts, col, w in queue:
            cv.polylines(marks, [pts], False, col, w, cv.LINE_AA, 2)
        curve(i)
        if test and i not in (
            0,
            24,
            50,
            118,
            185,
            295,
            387,
            495,
            593,
            810,
            966,
            1200,
            1440,
            1598,
            1740,
            1799,
        ):
            continue
        x = camera(i)
        sl = np.s_[64:1984, x : x + 1080]
        out = cv.add(board[sl], cv.multiply(marks[sl], shade[sl], scale=1 / 255))
        yy = y - 64
        xx = clock(i + 1) - x
        for s in [-1, 1]:
            v = yy + s * 89
            cv.fillConvexPoly(
                out,
                np.array([[xx - 9, v + s * 11], [xx + 9, v + s * 11], [xx, v - s * 3]], "i"),
                242,
                cv.LINE_AA,
            )
        cv.line(out, (xx, yy - 89), (xx, yy + 89), 237, 2, cv.LINE_AA)
        if test:
            cv.imwrite(
                name + str(i) + ".png", cv.resize(out, (405, 720), interpolation=cv.INTER_AREA)
            )
        else:
            proc.stdin.write(out.tobytes())
            if i % 600 == 0:
                print(name, i, flush=True)
    cv.imwrite(name + "-slate.png", cv.add(board, cv.multiply(marks, shade, scale=1 / 255)))
    if not test:
        proc.stdin.close()
        assert proc.wait() == 0


if __name__ == "__main__":
    run(sys.argv[1])
