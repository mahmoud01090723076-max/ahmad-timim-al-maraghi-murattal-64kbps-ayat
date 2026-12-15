#!/usr/bin/env python3
"""
Move every boundary that lands inside a word to the end of that word.

checks.check_boundary only reports REVIEW when it finds no usable point at all, and
it tolerates a cut inside a long word when the cut is close to one of its edges
(the "inside_word_near_edge" case). On a stretched madd that tolerance lets a cut
sit in the middle of the sound: on surah 41 the first file came out 0.25 s long
with the rest of «حم» in the next file.

This pass looks at every boundary, not only the REVIEW ones. For each it
transcribes a window around the cut from the master, and if the cut falls inside a
word it moves the cut to the end of that word plus 0.06 s, re-cuts the two files
either side, and records the boundary as MAWSUL with the reason.

    python3 scripts/madd_pass.py --surah 41 --audio J --text uthmani.json --out out/041
    python3 scripts/madd_pass.py --surah 41 ... --dry-run

Run it after align_surah.py and basmala_split.py, before round_trip_check.
"""

import argparse
import csv
import gc
import json
import os
import subprocess
import sys

import difflib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import align_surah as A
import checks

EDGE_PAD = 0.06
RADIUS = 8.0
SILENCE_DB = 12.0


def similar(a, b):
    return a == b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.75


def pcm(path, t0, dur):
    raw = subprocess.run(["ffmpeg", "-v", "quiet", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}",
                          "-i", path, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, dtype="<f4")


def cut_file(src, out_path, start, end, bitrate):
    subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-ss", f"{start:.3f}",
                    "-t", f"{end - start:.3f}", "-i", src, "-ac", "1", "-ar", "44100",
                    "-c:a", "libmp3lame", "-b:a", bitrate, out_path], check=True)
    return float(subprocess.run(["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
                                 "-of", "csv=p=0", out_path],
                                capture_output=True, text=True).stdout.strip() or 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surah", type=int, required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--text", default="/data/quran/uthmani.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=A.DEFAULT_MODEL)
    ap.add_argument("--compute", default=A.DEFAULT_COMPUTE)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bitrate", default="64k")
    ap.add_argument("--radius", type=float, default=RADIUS)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src = os.path.join(args.audio, "%03d.mp3" % args.surah)
    man_path = os.path.join(args.out, "manifest.json")
    rep_path = os.path.join(args.out, "report.csv")
    for p in (src, man_path, rep_path):
        if not os.path.exists(p):
            sys.exit("missing: %s" % p)
    manifest = json.load(open(man_path, encoding="utf-8"))
    ay = manifest["ayahs"]
    rows = list(csv.DictReader(open(rep_path, newline="", encoding="utf-8")))
    offset = 1 if int(ay[0].get("ayah", 1)) == 0 else 0
    texts, _ = A.load_text(args.text, args.surah)
    texts = [checks.normalize(t) for t in texts]

    def text_of(i):
        """Normalised words of manifest entry i (entry 0 is the basmala when present)."""
        if offset and i == 0:
            return texts[0][:4]
        return texts[ay[i]["ayah"] - 1]

    moved = 0
    for r in rows:
        if not str(r.get("boundary", "")).isdigit():
            continue
        k = int(r["boundary"])
        left, right = k - 1 + offset, k + offset
        if left < 0 or right >= len(ay):
            continue
        t = float(r["time"])
        w0 = max(0.0, t - args.radius)
        wav = "/tmp/_mp_%03d.wav" % args.surah
        subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-ss", f"{w0:.3f}",
                        "-t", f"{2 * args.radius:.3f}", "-i", src, "-ac", "1", "-ar", "16000", wav],
                       check=True)
        words, model = A.transcribe(wav, args.model, args.compute, args.device)
        del model          # A.transcribe builds a model per call; holding two is an OOM
        gc.collect()
        spans = checks.word_spans(words, offset=w0)
        idx = checks.inside_word(spans, t)
        if idx is None:
            continue
        s, e, toks = spans[idx]
        # whisper stretches words across pauses, so its span alone is not evidence:
        # if the cut sits in real silence the audio is not inside any word. The
        # threshold is taken over the whole 2*radius window, not over a sliver
        # around the cut, or a mostly-silent sliver sets its threshold at the noise
        # floor and never looks silent.
        x = pcm(src, w0, 2 * args.radius)
        if len(x) >= 320:
            ldb = checks.frame_db(x)
            lthr = checks.silence_threshold(ldb)
            kc = min(len(ldb) - 1, max(0, int((t - w0) * 1000 / checks.FRAME_MS)))
            if float(ldb[kc]) < lthr:
                print("  boundary %d at %.3f: span %r covers it but the frame is %.1f dB "
                      "(below %.1f), the cut is in silence, left alone"
                      % (k, t, " ".join(toks), float(ldb[kc]), lthr))
                continue
        # which ayah owns this word? the cut goes to that side, so a madd is never
        # split and never lands in the wrong file
        left_t = text_of(left)
        right_t = text_of(right)
        left_last = left_t[-1] if left_t else ""
        right_first = right_t[0] if right_t else ""
        belongs_right = any(similar(tk, right_first) for tk in toks)
        belongs_left = any(similar(tk, left_last) for tk in toks)
        if belongs_right and not belongs_left:
            new_t = round(max(0.0, s - EDGE_PAD), 3)
            side = "before (word starts the next ayah)"
        elif belongs_left and not belongs_right:
            new_t = round(e + EDGE_PAD, 3)
            side = "after (word ends this ayah)"
        else:
            print("  boundary %d at %.3f inside %r: cannot tell which ayah owns it "
                  "(left %r, right %r), left alone" % (k, t, " ".join(toks), left_last, right_first))
            continue
        if new_t >= ay[right]["end"] - 0.02 or new_t <= ay[left]["start"] + 0.02:
            print("  boundary %d: inside %r but no room to move (%.3f)" % (k, " ".join(toks), new_t))
            continue
        print("  boundary %d at %.3f inside %r -> %.3f, %s (MAWSUL)"
              % (k, t, " ".join(toks), new_t, side), flush=True)
        if args.dry_run:
            moved += 1
            continue
        d1 = cut_file(src, os.path.join(args.out, ay[left]["file"]), ay[left]["start"], new_t, args.bitrate)
        d2 = cut_file(src, os.path.join(args.out, ay[right]["file"]), new_t, ay[right]["end"], args.bitrate)
        ay[left].update(end=round(new_t, 3), duration=round(d1, 3))
        ay[right].update(start=round(new_t, 3), duration=round(d2, 3))
        r.update(time=new_t, status="MAWSUL", moved="madd_end",
                 note=(r.get("note", "") + " | mawsu_l: cut was inside %r, moved to its end"
                       % " ".join(toks)).strip(" |"))
        moved += 1

    if args.dry_run or not moved:
        print("surah %d: %d boundary(ies) %s" % (args.surah, moved, "to move" if args.dry_run else "inside a word"))
        return

    manifest["total_duration"] = round(sum(a["duration"] for a in ay), 3)
    manifest["source_duration"] = round(ay[-1]["end"] - manifest.get("s0", ay[0]["start"]), 3)
    json.dump(manifest, open(man_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(rep_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("surah %d: %d boundary(ies) moved to a word end, total %.3fs = last end - s0 %.3fs"
          % (args.surah, moved, manifest["total_duration"], manifest["source_duration"]))


if __name__ == "__main__":
    main()
