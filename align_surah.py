#!/usr/bin/env python3
"""
Cut one surah of the Maraghi murattal into one 64k mono mp3 per ayah.

    python3 align_surah.py --surah 78 --audio /data/maraghi/A --out /work/out/078

Pipeline
  1. transcribe the surah with faster-whisper (word timestamps)
  2. DP-align the ASR words to the Uthmani text of the surah
  3. set one boundary per ayah, then run the four mandatory checks in checks.py
  4. cut, encode 64k mono 44.1 kHz, write manifest.json and report.csv

Nothing here normalises, filters or otherwise touches the audio before cutting.
"""

import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np

import checks
import watermark

DEFAULT_MODEL = "small"
DEFAULT_COMPUTE = "int8"


def recitation_end(path, template, fallback_window=30.0):
    """End of the recitation: before the spoken watermark, or the last speech."""
    wm_start, score = watermark.find_watermark(path, template)
    if wm_start is not None:
        return wm_start, True, round(score, 3)
    x = checks.decode_pcm(path)
    db = checks.frame_db(x)
    thr = checks.silence_threshold(db)
    tail = db[-int(fallback_window * 100):]
    idx = len(tail) - 1
    while idx > 0 and tail[idx] < thr:
        idx -= 1
    end = (len(db) - len(tail) + idx + 1) * checks.FRAME_MS / 1000.0
    return end, False, round(float(score), 3)


def load_text(path, surah):
    data = json.load(open(path, encoding="utf-8"))
    entry = data[str(surah)]
    return entry["ayahs"], entry["ayah_count"]


def transcribe(path, model_name, compute_type, device):
    from faster_whisper import WhisperModel

    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    segments, _ = model.transcribe(
        path,
        language="ar",
        beam_size=1,
        temperature=0,
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=False,
    )
    words = []
    for seg in segments:
        for w in seg.words or []:
            words.append([float(w.start), float(w.end), w.word])
    return words, model


def dp_align(verse_tokens, asr_tokens, match=2.0, mismatch=-0.7, gap=-1.0):
    """Needleman-Wunsch. Returns {verse_token_index: asr_token_index} for matches."""
    n, m = len(verse_tokens), len(asr_tokens)
    score = np.zeros((n + 1, m + 1))
    back = np.zeros((n + 1, m + 1), dtype=np.int8)
    score[:, 0] = np.arange(n + 1) * gap
    score[0, :] = np.arange(m + 1) * gap
    back[1:, 0] = 1
    back[0, 1:] = 2
    for i in range(1, n + 1):
        a = verse_tokens[i - 1]
        row, prev = score[i], score[i - 1]
        for j in range(1, m + 1):
            s = match if a == asr_tokens[j - 1] else mismatch
            x, y, z = prev[j - 1] + s, prev[j] + gap, row[j - 1] + gap
            if x >= y and x >= z:
                row[j], back[i, j] = x, 0
            elif y >= z:
                row[j], back[i, j] = y, 1
            else:
                row[j], back[i, j] = z, 2
    out = {}
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and back[i, j] == 0:
            if verse_tokens[i - 1] == asr_tokens[j - 1]:
                out[i - 1] = j - 1
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or back[i, j] == 1):
            i -= 1
        else:
            j -= 1
    return out


def build_boundaries(words, verse_tokens, verse_owner):
    """Initial boundaries from the word assignment, one per ayah."""
    asr_tokens, asr_owner = [], []
    for idx, w in enumerate(words):
        for t in checks.normalize(w[2]):
            asr_tokens.append(t)
            asr_owner.append(idx)
    match = dp_align(verse_tokens, asr_tokens)
    first, last = {}, {}
    for vi, ai in match.items():
        v = verse_owner[vi]
        w = asr_owner[ai]
        first[v] = min(first.get(v, 10 ** 9), w)
        last[v] = max(last.get(v, -1), w)
    n_ayah = max(verse_owner) + 1
    bounds = [words[0][0]]
    for v in range(n_ayah - 1):
        if v in last and (v + 1) in first:
            bounds.append((words[last[v]][1] + words[first[v + 1]][0]) / 2)
        else:
            bounds.append(None)
    bounds.append(words[-1][1])
    # interpolate ayahs the aligner could not place, then keep order
    known = [(k, b) for k, b in enumerate(bounds) if b is not None]
    for k, b in enumerate(bounds):
        if b is None:
            prev = [x for x in known if x[0] < k][-1]
            nxt = [x for x in known if x[0] > k][0]
            bounds[k] = prev[1] + (nxt[1] - prev[1]) * (k - prev[0]) / (nxt[0] - prev[0])
    for k in range(1, len(bounds)):
        bounds[k] = max(bounds[k], bounds[k - 1] + 0.4)
    return bounds, first, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surah", type=int, required=True)
    ap.add_argument("--audio", required=True, help="directory holding 001.mp3 ... 114.mp3")
    ap.add_argument("--text", default="/data/quran/uthmani.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--compute", default=DEFAULT_COMPUTE)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bitrate", default="64k")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    src = os.path.join(args.audio, f"{args.surah:03d}.mp3")
    if not os.path.exists(src):
        sys.exit(f"missing audio: {src}")

    ayahs, count = load_text(args.text, args.surah)
    verse_tokens, verse_owner = [], []
    for vi, text in enumerate(ayahs):
        toks = checks.normalize(text)
        verse_tokens += toks
        verse_owner += [vi] * len(toks)

    template = watermark.build_template(os.path.join(args.audio, "078.mp3"))
    end_of_recitation, wm_found, wm_score = recitation_end(src, template)

    # transcribe only the recitation, never the watermark
    rec_wav = "/tmp/_surah_%03d.wav" % args.surah
    subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-t", f"{end_of_recitation:.3f}",
                    "-i", src, "-ac", "1", "-ar", "16000", rec_wav], check=True)
    words, model = transcribe(rec_wav, args.model, args.compute, args.device)
    spans = checks.word_spans(words)

    x = checks.decode_pcm(src)
    db = checks.frame_db(x)
    thr = checks.silence_threshold(db)

    bounds, first, last = build_boundaries(words, verse_tokens, verse_owner)

    # run the mandatory checks on every internal boundary
    rows, accepted = [], []
    for k in range(1, len(bounds) - 1):
        prev_last = checks.normalize(ayahs[k - 1])[-1]
        next_first = checks.normalize(ayahs[k])[0]
        ok, t, detail = checks.check_boundary(spans, db, thr, bounds[k], prev_last, next_first)
        if not ok:
            t2 = t
            ok2, t2, detail2 = checks.check_boundary(spans, db, thr, t, prev_last, next_first)
            ok, t, detail = ok2, t2, detail2
        bounds[k] = t
        accepted.append(detail.get("status","REVIEW"))
        rows.append({"boundary": k, "time": round(t, 3), "status": detail.get("status","REVIEW"), **detail})
    for k in range(1, len(bounds)):
        bounds[k] = max(bounds[k], bounds[k - 1] + 0.4)

    manifest = {"surah": args.surah, "ayah_count": count, "bitrate": args.bitrate,
                "channels": 1, "sample_rate": 44100, "source": src,
                "end_of_recitation": round(end_of_recitation, 3),
                "watermark_found": wm_found, "watermark_score": wm_score,
                "ayahs": []}
    durations = []
    for i in range(count):
        a, b = bounds[i], bounds[i + 1]
        fn = os.path.join(args.out, f"{args.surah:03d}_{i + 1:03d}.mp3")
        subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}",
                        "-i", src, "-ac", "1", "-ar", "44100", "-c:a", "libmp3lame",
                        "-b:a", args.bitrate, fn], check=True)
        dur = float(subprocess.run(["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
                                    "-of", "csv=p=0", fn], capture_output=True, text=True).stdout.strip() or 0)
        durations.append(dur)
        manifest["ayahs"].append({"ayah": i + 1, "file": os.path.basename(fn),
                                  "start": round(a, 3), "end": round(b, 3), "duration": round(dur, 3)})

    manifest["total_duration"] = round(sum(durations), 3)
    manifest["source_duration"] = round(bounds[-1] - bounds[0], 3)
    json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), ensure_ascii=False, indent=1)

    with open(os.path.join(args.out, "report.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["boundary", "time", "status", "level", "tail", "head", "moved"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in w.fieldnames})

    bad = [r["boundary"] for r in rows if r["status"] == "REVIEW"]
    print(f"watermark={wm_found} score={wm_score} end_of_recitation={end_of_recitation:.2f}s")
    print(f"surah {args.surah}: {count} ayahs, {len(durations)} files, "
          f"total {manifest['total_duration']}s vs source {manifest['source_duration']}s, "
          f"REVIEW boundaries: {bad if bad else 'none'}")


if __name__ == "__main__":
    main()
