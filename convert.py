"""Calculate both channels and draw the animated slate from a local audio file."""

import argparse
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Local audio file, starting at the beginning of the track"
    )
    parser.add_argument("--mode", choices=("full", "notes", "both"), default="full")
    parser.add_argument(
        "--audio-only", action="store_true", help="Stop after writing WAV and calculation data"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "build")
    args = parser.parse_args()
    audio = args.source.expanduser().resolve()
    if not audio.is_file():
        parser.error(f"File not found: {audio}")
    out = args.out.expanduser().resolve()
    if audio.parent == out:
        parser.error("Please use a separate output directory.")
    for binary in ["ffmpeg"] if args.audio_only else ["ffmpeg", "ffprobe"]:
        if not shutil.which(binary):
            parser.error(f"Missing {binary} in PATH.")
    for mod in ["numpy"] if args.audio_only else ["numpy", "cv2"]:
        if importlib.util.find_spec(mod) is None:
            parser.error(f"Missing module {mod}. See README.md for installation.")
    out.mkdir(parents=True, exist_ok=True)

    def run(script, *extra):
        print(f"Calculating with {script}.py", flush=True)
        subprocess.run([sys.executable, str(SRC / (script + ".py")), *extra], cwd=out, check=True)

    try:
        if args.mode in ("full", "both"):
            run("measure", str(audio))
            run("synthesis")
            if not args.audio_only:
                run("render", "Calculated")
                run("verify", "Calculated")
        if args.mode in ("notes", "both"):
            run("analyze", str(audio))
            run("express", str(audio))
            run("instruments")
            if not args.audio_only:
                run("render", "Notes")
                run("verify", "Notes")
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from None
    print(f"Output: {out}")


if __name__ == "__main__":
    main()
