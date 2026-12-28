import json
import subprocess
import sys

import numpy as np


def cmd(*args):
    return subprocess.check_output(args)


for key in sys.argv[1:]:
    vid = "Writing-" + key + ".mp4"
    wav = key + ".wav"
    v, a = json.loads(
        cmd(
            "ffprobe",
            "-v",
            "error",
            "-of",
            "json",
            "-show_entries",
            "stream=duration,width,height,nb_frames,r_frame_rate,sample_rate,codec_name",
            vid,
        )
    )["streams"]
    print(key, v, a, flush=True)
    assert (v["width"], v["height"], v["r_frame_rate"], v["nb_frames"]) == (
        1080,
        1920,
        "60/1",
        "1800",
    )
    assert float(v["duration"]) == float(a["duration"]) == 30.0
    data = dict(np.load(key + "-data.npz"))

    def decode(file):
        return np.frombuffer(
            cmd("ffmpeg", "-v", "error", "-i", file, "-map", "0:a:0", "-f", "f32le", "-"), "<f4"
        ).reshape(-1, 2)[:1323000]

    reference = decode(wav)
    sound = decode(vid)
    base = np.stack((data["x"], data["z"]), axis=1)
    assert np.max(np.abs(base - reference)) < 3e-7
    if key == "Calculated":
        x = data["g"] * (data["r"] + data["u"] + data["v"] + data["a"] + data["b"])
    else:
        x = 0.91 * np.tanh(0.921 * (data["m"] + data["b"] + data["d"] + data["a"])) * data["E"]
    print("max formula discrepancy", np.max(abs(x - reference[:, 0])), flush=True)
    assert np.max(abs(x - reference[:, 0])) < 5e-7
    print("correlation", np.corrcoef(base.ravel(), sound.ravel())[0, 1], flush=True)
    assert np.corrcoef(base.ravel(), sound.ravel())[0, 1] > 0.995
    assert not cmd("ffmpeg", "-v", "error", "-xerror", "-i", vid, "-f", "null", "-")
    print("Decode verified.", flush=True)
