#!/usr/bin/env python3
"""
Trim the silence that the cut left at the head or the tail of a file.

tail_trim.py fixes the end of the last ayah file, and nothing watched the head of a
file or a long pause left inside a cut. Independent checks found 008_000 and 033_000
opening with about 5.3 s of silence before the basmala (s0 was placed at 0), 024_000
with 2.06 s, 032_001 with 1.63 s of silence at its tail, and 001_007 short of the last
word by 0.56 s.

    python3 scripts/silence_trim.py --surah 8 --audio J --out out/008
    python3 scripts/silence_trim.py --surah 8 --audio J --out out/008 --dry-run

Rules, applied to every file of the surah, the basmala file included:
  leading silence  > 0.5 s  ->  start at the first speech frame - 0.06 s
  trailing silence > 1.0 s  ->  end   at the last  speech frame + 0.06 s
Anything shorter is left alone. No audio is filtered, normalised or re-encoded beyond
the cut itself, which is taken from the master again at the new times.

The last file of surah 114 keeps «صدق الله العظيم»: the trailing rule only ever trims
silence, and the words are speech, so the phrase stays inside the file.

Run it after tail_trim.py, and it rewrites manifest.json so the durations still add up
to the recitation span:

    align_surah.py -> gap_audit.py -> loop_fix.py -> boundary_fix.py
      -> basmala_split.py -> round_trip_check.py -> tail_trim.py -> silence_trim.py
"""

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import checks

LEAD_MAX = 0.50
TAIL_MAX = 1.00
PAD = 0.06


def duration_of(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", path], capture_output=True, text=True).stdout
    return float(out.strip() or 0.0)


def edges(path):
    """(seconds of silence at the head, at the tail) for one file."""
    x = checks.decode_pcm(path)
    if len(x) == 0:
        return 0.0, 0.0
    db = checks.frame_db(x)
    thr = checks.silence_threshold(db)
    speech = db > thr
    if not speech.any():
        return 0.0, 0.0
    first = int(speech.argmax())
    last = int(len(speech) - speech[::-1].argmax())
    ms = checks.FRAME_MS / 1000.0
    return first * ms, (len(db) - last) * ms


def cut(src, out_path, start, end, bitrate="64k"):
    subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-ss", f"{start:.3f}",
                    "-to", f"{end:.3f}", "-i", src, "-ac", "1", "-ar", "44100",
                    "-b:a", bitrate, out_path], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surah", type=int, required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bitrate", default="64k")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src = os.path.join(args.audio, "%03d.mp3" % args.surah)
    man_path = os.path.join(args.out, "manifest.json")
    manifest = json.load(open(man_path, encoding="utf-8"))
    changed = 0
    trimmed = 0.0
    # only the two ends of the surah: the dead air before the basmala and after the
    # last word. The pause between two ayahs is the reciter's own stop and every file
    # already carries its share of it, so the files in between are left alone.
    keep = {0, len(manifest["ayahs"]) - 1}
    for idx, rec in enumerate(manifest["ayahs"]):
        if idx not in keep:
            continue
        path = os.path.join(args.out, rec["file"])
        if not os.path.exists(path):
            continue
        lead, trail = edges(path)
        start, end = float(rec["start"]), float(rec["end"])
        new_start, new_end = start, end
        if idx == 0 and lead > LEAD_MAX:
            new_start = start + lead - PAD
        if idx == len(manifest["ayahs"]) - 1 and trail > TAIL_MAX:
            new_end = end - trail + PAD
        if abs(new_start - start) < 0.005 and abs(new_end - end) < 0.005:
            continue
        changed += 1
        print("  %s lead %.2fs tail %.2fs: %.3f-%.3f -> %.3f-%.3f"
              % (rec["file"], lead, trail, start, end, new_start, new_end), flush=True)
        if args.dry_run:
            continue
        cut(src, path, new_start, new_end, args.bitrate)
        trimmed += (new_start - start) + (end - new_end)
        rec["start"], rec["end"] = round(new_start, 3), round(new_end, 3)
        rec["duration"] = round(duration_of(path), 3)
    if args.dry_run:
        print("surah %d: %d file(s) would be trimmed" % (args.surah, changed))
        return 0
    if changed:
        total = round(sum(float(r["duration"]) for r in manifest["ayahs"]), 3)
        span = round(float(manifest["ayahs"][-1]["end"]) - float(manifest["ayahs"][0]["start"]), 3)
        manifest["total_duration"] = total
        manifest["silence_trim"] = {"files": changed, "trimmed_seconds": round(trimmed, 3),
                                   "total_duration": total}
        json.dump(manifest, open(man_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("surah %d: trimmed %d file(s), removed %.3fs, total %.3fs, span %.3fs,"
              " total+removed %.3fs" % (args.surah, changed, trimmed, total, span, total + trimmed))
    else:
        print("surah %d: no file has more than %.1fs head or %.1fs tail silence"
              % (args.surah, LEAD_MAX, TAIL_MAX))
    return 0


if __name__ == "__main__":
    sys.exit(main())
