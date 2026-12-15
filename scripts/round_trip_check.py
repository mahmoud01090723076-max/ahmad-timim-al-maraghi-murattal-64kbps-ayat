#!/usr/bin/env python3
"""
METHOD test 4 (round-trip) for every boundary of one surah, run after the cut.

For each boundary the master is transcribed on both sides of the cut point - never
the cut file - in a 2.5 s window, widened to 4 s when 2.5 s does not return enough
text. The two sides must not overlap: the tail may not contain the first word of the
next ayah and the head may not contain the last word of the previous ayah.

    python3 scripts/round_trip_check.py --surah 58 --audio J --text uthmani.json --out out/058

Writes <out>/roundtrip.csv (one row per boundary) and <out>/roundtrip.json (verdict).
Exit code 0 when every boundary is OK, 1 when any boundary is REVIEW.

Matching (the project's shared wording)
  1. checks.normalize() normalises both sides before any comparison.
  2. A word counts as present when its Levenshtein similarity to an ASR token is
     >= 0.75, or when it appears inside a merged token (الذيهم holds الذي + هم).
  3. A word from the other side counts as leaked only at >= 0.85, so عم and عن are
     not treated as the same word.
  4. A boundary is OK only when the two required words are present on their own
     side and nothing leaked across. The align status is recorded, never used as
     the verdict.
"""

import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import checks

WINDOW = 2.5
FALLBACK = 4.0
PRESENT_SIM = 0.75
LEAK_SIM = 0.85
BASMALA = ["بسم", "الله", "الرحمن", "الرحيم"]
FIELDS = ["boundary", "time", "align_status", "window", "tail_text", "head_text",
          "tail_sim", "head_sim", "tail_ok", "head_ok", "leak_tail", "leak_head", "result"]


def levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def similarity(a, b):
    if not a or not b:
        return 0.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b))


def present(tokens, word):
    """(found, best similarity) for `word` in the ASR token list."""
    joined = "".join(tokens)
    best = 0.0
    if len(word) >= 3 and word in joined:
        best = 1.0
    for t in tokens:
        s = similarity(t, word)
        if s > best:
            best = s
        if len(word) >= 3 and word in t:
            best = max(best, PRESENT_SIM)
    return best >= PRESENT_SIM, round(best, 3)


def leaked(tokens, word):
    joined = "".join(tokens)
    if len(word) >= 3 and word in joined:
        return True
    return any(similarity(t, word) >= LEAK_SIM for t in tokens)


def make_transcriber(model):
    def transcribe(path):
        segments, _ = model.transcribe(path, language="ar", beam_size=1, temperature=0,
                                       word_timestamps=True, vad_filter=False,
                                       condition_on_previous_text=False)
        return " ".join(w.word for s in segments for w in (s.words or []))
    return transcribe


def side(transcribe, master, t, forward):
    """Transcription of one side of the cut, read from the master."""
    toks = []
    for w in (WINDOW, FALLBACK):
        if forward:
            start, end = t, t + w
        else:
            start, end = t - w, t
        toks = checks.round_trip(master, max(0.0, start), end, transcribe)
        if len(toks) >= 2:
            return toks, w
    return toks, FALLBACK


def check(surah, audio_dir, text_path, out_dir, model_name, compute, device):
    master = os.path.join(audio_dir, "%03d.mp3" % surah)
    manifest = json.load(open(os.path.join(out_dir, "manifest.json"), encoding="utf-8"))
    rows = list(csv.DictReader(open(os.path.join(out_dir, "report.csv"), newline="", encoding="utf-8")))
    ayahs = json.load(open(text_path, encoding="utf-8"))[str(surah)]["ayahs"]
    norm = [checks.normalize(a) for a in ayahs]
    # uthmani.json carries the basmala inside ayah 1 of every surah except 1 and 9,
    # but the build cuts it out into NNN_000.mp3: ayah 1's file starts after it, so the
    # basmala tokens must not be required at the head of ayah 1 or at the tail of
    # boundary 1. Surah 1 keeps isti'adha + basmala + ayah 1 in one file; surah 9 has
    # neither, and its ayah 1 text has no basmala to strip.
    if surah not in (1, 9) and norm and norm[0][:4] == BASMALA:
        norm[0] = norm[0][4:]

    from faster_whisper import WhisperModel
    model = WhisperModel(model_name, device=device, compute_type=compute)
    transcribe = make_transcriber(model)

    out_rows, verdict = [], []
    for r in rows:
        b = int(r["boundary"])
        t = float(r["time"])
        if b == 0:
            prev_words, next_words = BASMALA, norm[0] if norm else []
        elif b <= len(norm) - 1:
            prev_words, next_words = norm[b - 1], norm[b]
        else:
            continue  # the tail row has no next ayah
        if not prev_words or not next_words:
            continue
        need_tail = prev_words[-2:]
        need_head = next_words[:2]
        tail, wt = side(transcribe, master, t, forward=False)
        head, wh = side(transcribe, master, t, forward=True)
        tail_hits = [present(tail, w) for w in need_tail]
        head_hits = [present(head, w) for w in need_head]
        tail_ok = all(h[0] for h in tail_hits)
        head_ok = all(h[0] for h in head_hits)
        leak_tail = leaked(tail, next_words[0])
        leak_head = leaked(head, prev_words[-1])
        ok = tail_ok and head_ok and not leak_tail and not leak_head
        out_rows.append({
            "boundary": b, "time": round(t, 3), "align_status": r.get("status", ""),
            "window": "%s/%s" % (wt, wh),
            "tail_text": " ".join(tail), "head_text": " ".join(head),
            "tail_sim": max([h[1] for h in tail_hits] or [0]),
            "head_sim": max([h[1] for h in head_hits] or [0]),
            "tail_ok": tail_ok, "head_ok": head_ok,
            "leak_tail": leak_tail, "leak_head": leak_head,
            "result": "OK" if ok else "REVIEW",
        })
        verdict.append({"boundary": b, "result": "OK" if ok else "REVIEW"})

    with open(os.path.join(out_dir, "roundtrip.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in out_rows:
            w.writerow(r)
    bad = [r["boundary"] for r in out_rows if r["result"] != "OK"]
    summary = {"surah": surah, "boundaries": len(out_rows), "ok": len(out_rows) - len(bad),
               "review": bad, "passed": not bad and out_rows,
               "window": WINDOW, "fallback": FALLBACK}
    json.dump(summary, open(os.path.join(out_dir, "roundtrip.json"), "w"), ensure_ascii=False, indent=1)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surah", type=int, required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--text", default="uthmani.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="small")
    ap.add_argument("--compute", default="int8")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    s = check(args.surah, args.audio, args.text, args.out, args.model, args.compute, args.device)
    print("surah %d: round-trip %d boundaries, %d OK, REVIEW %s"
          % (s["surah"], s["boundaries"], s["ok"], s["review"] if s["review"] else "none"))
    sys.exit(0 if s["passed"] else 1)


if __name__ == "__main__":
    main()
