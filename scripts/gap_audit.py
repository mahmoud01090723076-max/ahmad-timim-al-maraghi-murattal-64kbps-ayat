#!/usr/bin/env python3
"""
Find the places where the transcription dropped real recitation, and fill them in.

whisper sometimes stops listening for a stretch and starts again later: on surah 16 a
chunk ended at 473.7 s and the next word began at 486.06 s, twelve seconds of
continuous speech that never reached the words list. The alignment then spreads its
boundaries over a hole and the surah looks fine while an ayah is missing.

    python3 scripts/gap_audit.py --surah 16 --audio J --text uthmani.json --out out/016

For every gap longer than --max-gap between two consecutive words it measures the
master's energy inside the gap. If there is real speech there it transcribes the gap
plus two seconds either side (the pack's settings, temperature fallback), merges the
new words into words.json in order, and looks again, up to --rounds times. A gap that
still has speech after that is reported as REVIEW for the surah.

It rewrites words.json, so run it between align_surah.py and boundary_fix.py:

    align_surah.py -> gap_audit.py -> boundary_fix.py -> basmala_split.py
      -> round_trip_check.py -> tail_trim.py
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import align_surah as A
import checks

SPEECH_DB = 12.0      # a frame counts as speech above median - this
MIN_SPEECH_S = 0.40   # this much speech inside a gap means words were dropped


def pcm(path, t0, dur):
    raw = subprocess.run(["ffmpeg", "-v", "quiet", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}",
                          "-i", path, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, dtype="<f4")


def speech_seconds(path, a, b, context=6.0):
    """Seconds of real speech inside [a, b], thresholded on the surrounding audio."""
    lo = max(0.0, a - context)
    x = pcm(path, lo, (b - lo) + context)
    if len(x) < 1600:
        return 0.0
    db = checks.frame_db(x)
    speech = db[db > np.percentile(db, 60)]
    thr = float(np.median(speech) - SPEECH_DB)
    i0 = max(0, int((a - lo) * 1000 / checks.FRAME_MS))
    i1 = min(len(db), int((b - lo) * 1000 / checks.FRAME_MS))
    if i1 <= i0:
        return 0.0
    return float((db[i0:i1] > thr).sum()) * checks.FRAME_MS / 1000.0


_MODEL = [None]


def get_model():
    if _MODEL[0] is None:
        from faster_whisper import WhisperModel
        _MODEL[0] = WhisperModel(A.DEFAULT_MODEL, device="cpu", compute_type=A.DEFAULT_COMPUTE)
    return _MODEL[0]


def transcribe_window(path, start, dur):
    """Re-transcribe one window with the pack's settings, temperature fallback on silence."""
    wav = "/tmp/_gap.wav"
    subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
                    "-i", path, "-ac", "1", "-ar", "16000", wav], check=True)
    model = get_model()
    words = []
    for temp in (0, 0.2, 0.4):
        segments, _ = model.transcribe(wav, language="ar", beam_size=1, temperature=temp,
                                       word_timestamps=True, vad_filter=False,
                                       condition_on_previous_text=False)
        words = [[float(w.start) + start, float(w.end) + start, w.word]
                 for seg in segments for w in (seg.words or [])]
        if words:
            break
    return words


def dedupe_by_time(words, min_gap=0.15):
    """Keep one copy of each word: the overlap regions are transcribed twice.

    Two words are the same word when their midpoints are closer than min_gap; an
    overlap test also drops a genuinely new word that merely starts a little before
    the previous one ended, which is how recovered words disappeared.
    """
    words = sorted(words, key=lambda w: (float(w[0]), float(w[1])))
    out = []
    for w in words:
        mid = (float(w[0]) + float(w[1])) / 2.0
        if out:
            pmid = (float(out[-1][0]) + float(out[-1][1])) / 2.0
            if abs(mid - pmid) < min_gap:
                continue
        out.append(w)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surah", type=int, required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--text", default="/data/quran/uthmani.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-gap", type=float, default=2.5)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src = os.path.join(args.audio, "%03d.mp3" % args.surah)
    words_path = os.path.join(args.out, "words.json")
    if not os.path.exists(words_path):
        sys.exit("missing %s (run align_surah.py first)" % words_path)
    data = json.load(open(words_path, encoding="utf-8"))
    words = data["words"]
    words.sort(key=lambda w: w[0])
    n_before = len(words)
    old_last_end = float(words[-1][1]) if words else 0.0

    done_path = os.path.join(args.out, "gap_audit.jsonl")
    done = set()
    if os.path.exists(done_path):
        for line in open(done_path, encoding="utf-8"):
            try:
                d = json.loads(line)
            except Exception:
                continue
            done.add((round(d["from"], 2), round(d["to"], 2)))

    filled, remaining = [], []
    for rnd in range(args.rounds + 1):
        gaps = []
        for i in range(len(words) - 1):
            a, b = float(words[i][1]), float(words[i + 1][0])
            if b - a < args.max_gap:
                continue
            if (round(a, 2), round(b, 2)) in done:
                continue
            sp = speech_seconds(src, a, b)
            if sp >= MIN_SPEECH_S:
                gaps.append((i, a, b, sp))
        if not gaps:
            break
        if rnd == args.rounds:
            remaining = [(a, b, sp) for i, a, b, sp in gaps]
            break
        for i, a, b, sp in gaps:
            w0 = max(0.0, a - 2.0)
            new = transcribe_window(src, w0, (b + 2.0) - w0)
            fresh = [w for w in new if a - 0.05 < (w[0] + w[1]) / 2.0 < b + 0.05]
            print("  gap %.2f-%.2f (%.1fs speech): %d word(s) recovered: %s"
                  % (a, b, sp, len(fresh), " ".join(x[2].strip() for x in fresh)[:70]), flush=True)
            if fresh:
                # keep everything before the hole and everything after it: the tail
                # after the gap used to be filtered out by an inverted test, which
                # dropped hundreds of words from words.json
                before = words[:i + 1]
                after = [w for w in words[i + 1:] if float(w[0]) >= b - 0.05]
                words = dedupe_by_time(before + fresh + after)
                filled.append({"from": round(a, 3), "to": round(b, 3),
                               "speech": round(sp, 3), "words": len(fresh)})
                break        # indices moved, rescan
        else:
            break

    man_path0 = os.path.join(args.out, "manifest.json")
    if os.path.exists(man_path0):
        m0 = json.load(open(man_path0, encoding="utf-8"))
        end_rec = float(m0.get("end_of_recitation", 0))
        last_end = float(words[-1][1]) if words else 0.0
        if end_rec - last_end > args.max_gap and (round(last_end, 2), round(end_rec, 2)) not in done:
            sp = speech_seconds(src, last_end, end_rec)
            if sp >= MIN_SPEECH_S:
                w0 = max(0.0, last_end - 2.0)
                new = transcribe_window(src, w0, end_rec + 2.0 - w0)
                fresh = [w for w in new if float(w[0]) > last_end - 0.05]
                print("  tail gap %.2f-%.2f (%.1fs speech): %d word(s) recovered: %s"
                      % (last_end, end_rec, sp, len(fresh),
                         " ".join(x[2].strip() for x in fresh)[:70]), flush=True)
                with open(done_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"from": round(last_end, 3), "to": round(end_rec, 3),
                                         "speech": round(sp, 3), "words": len(fresh)}) + "\n")
                if fresh:
                    words = dedupe_by_time(words + [w for w in fresh if float(w[0]) >= last_end - 0.05])
                    filled.append({"from": round(last_end, 3), "to": round(end_rec, 3),
                                   "speech": round(sp, 3), "words": len(fresh)})

    left_after = []
    for i in range(len(words) - 1):
        a, b = float(words[i][1]), float(words[i + 1][0])
        if b - a >= args.max_gap:
            sp = speech_seconds(src, a, b)
            if sp >= MIN_SPEECH_S:
                left_after.append((a, b, sp))
    if left_after:
        print("surah %d: %d gap(s) still hold speech after filling:" % (args.surah, len(left_after)))
        for a, b, sp in left_after:
            print("   %.2f-%.2f (%.1fs of speech)" % (a, b, sp))
        remaining = [(a, b, sp) for a, b, sp in left_after]

    if remaining:
        print("surah %d: %d gap(s) still hold speech after %d rounds, REVIEW:"
              % (args.surah, len(remaining), args.rounds))
        for a, b, sp in remaining:
            print("   %.2f-%.2f (%.1fs of speech)" % (a, b, sp))
    if not filled:
        print("surah %d: no dropped speech found in %d word gaps" % (args.surah, len(words) - 1))
        return 0 if not remaining else 1
    print("surah %d: filled %d gap(s), %d words added"
          % (args.surah, len(filled), sum(f["words"] for f in filled)))
    if _MODEL and _MODEL[0] is not None:
        _MODEL[0] = None
    if args.dry_run:
        return 0 if not remaining else 1

    words.sort(key=lambda w: w[0])
    if len(words) < n_before:
        print("surah %d: REFUSING to write, %d words would become %d"
              % (args.surah, n_before, len(words)))
        return 1
    if old_last_end - float(words[-1][1]) > 2.0:
        print("surah %d: REFUSING to write, last word would move from %.3f back to %.3f"
              % (args.surah, old_last_end, float(words[-1][1])))
        return 1
    data["words"] = words
    data["spans"] = [[round(float(w[0]), 3), round(float(w[1]), 3), w[2].strip()] for w in words]
    data["gap_audit"] = {"filled": filled, "remaining": [
        {"from": round(a, 3), "to": round(b, 3), "speech": round(sp, 3)}
        for a, b, sp in remaining]}
    json.dump(data, open(words_path, "w", encoding="utf-8"), ensure_ascii=False)

    man_path = os.path.join(args.out, "manifest.json")
    if os.path.exists(man_path):
        m = json.load(open(man_path, encoding="utf-8"))
        m["gap_audit"] = data["gap_audit"]
        json.dump(m, open(man_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0 if not remaining else 1


if __name__ == "__main__":
    sys.exit(main())
