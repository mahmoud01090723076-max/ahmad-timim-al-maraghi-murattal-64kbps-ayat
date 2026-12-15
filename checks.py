"""
Mandatory boundary checks for the aya-by-aya cut of the Maraghi mushaf.

Every boundary between ayah i and ayah i+1 must pass four tests, in order.
If a test fails the boundary is moved to the nearest valid point (search
window +/- SEARCH_S seconds). If no valid point exists the boundary is
marked REVIEW and is NOT silently accepted.

Test 1  never inside a word
Test 2  acoustic trim: the cut sits in silence, not mid-sound
Test 3  tail and head: last word complete, first word complete
Test 4  round-trip: transcribe both sides and confirm the words on each side
"""

import re
import subprocess

import numpy as np

# --- thresholds (do not change per agent) ---
FRAME_MS = 10
SILENCE_MARGIN_DB = 15.0     # silence = speech median - this
MIN_TAIL_S = 0.08            # silence after the last word of the ayah
MIN_HEAD_S = 0.08            # silence before the first word of the next ayah
SEARCH_S = 2.0               # how far a boundary may move to find a valid spot
EDGE_PAD_S = 0.06            # clearance kept from a word edge
ROUND_TRIP_S = 1.5           # audio checked on each side of a cut

AR_DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")


def normalize(text):
    """Normalize Arabic for token comparison. Returns a list of tokens."""
    t = AR_DIACRITICS.sub("", text)
    t = re.sub(r"[أإآٱ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    t = re.sub(r"[^\u0621-\u064a ]", " ", t)
    return [w for w in t.split() if w and not w.isdigit()]


def decode_pcm(path, sr=16000):
    raw = subprocess.run(
        ["ffmpeg", "-v", "quiet", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
        capture_output=True,
    ).stdout
    return np.frombuffer(raw, dtype="<f4")


def frame_db(x, sr=16000, frame_ms=FRAME_MS):
    hop = int(sr * frame_ms / 1000)
    n = len(x) // hop
    if n == 0:
        return np.zeros(0)
    frames = x[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    return 20 * np.log10(rms + 1e-12)


def silence_threshold(db):
    speech = db[db > np.percentile(db, 60)]
    return float(np.median(speech) - SILENCE_MARGIN_DB)


def silence_run_at(db, t, thr):
    """Length in seconds of the silent run containing time t."""
    k = int(t * 1000 / FRAME_MS)
    if k < 1 or k >= len(db) - 1:
        return 0.0
    a = k
    while a > 0 and db[a] < thr:
        a -= 1
    b = k
    while b < len(db) - 1 and db[b] < thr:
        b += 1
    return (b - a) * FRAME_MS / 1000.0


def word_spans(words, offset=0.0):
    """[(start, end, tokens)] for ASR words, digits dropped."""
    out = []
    for w in words:
        start, end, text = w[0] + offset, w[1] + offset, w[2]
        toks = normalize(text)
        if not toks:
            continue
        out.append((start, end, toks))
    return out


def inside_word(spans, t):
    for i, (s, e, toks) in enumerate(spans):
        if s < t < e:
            return i
    return None


def nearest_valid(spans, db, thr, t, lo, hi):
    """Nearest time to t in [lo, hi] that is in silence and not inside a word."""
    best, best_d = None, 1e9
    step = FRAME_MS / 1000.0
    n = int((hi - lo) / step)
    for i in range(n + 1):
        c = lo + i * step
        if inside_word(spans, c) is not None:
            continue
        if db[int(c * 1000 / FRAME_MS)] >= thr:
            continue
        d = abs(c - t)
        if d < best_d:
            best, best_d = c, d
    return best


def tail_head(spans, t):
    """(seconds after the last word ending before t, seconds before the next word starting after t)."""
    prev_end = max([e for s, e, _ in spans if e <= t + 1e-6], default=None)
    next_start = min([s for s, e, _ in spans if s >= t - 1e-6], default=None)
    tail = t - prev_end if prev_end is not None else None
    head = next_start - t if next_start is not None else None
    return tail, head


def check_boundary(spans, db, thr, t, prev_ayah_last_word, next_ayah_first_word):
    """Run tests 1-3. Returns (ok, new_t, detail dict)."""
    detail = {}
    idx = inside_word(spans, t)
    if idx is not None:
        s, e, toks = spans[idx]
        if len(toks) == 1 and toks[0] == next_ayah_first_word:
            t = s - EDGE_PAD_S
            detail["moved"] = "before_next_word"
        elif len(toks) == 1 and toks[-1] == prev_ayah_last_word:
            nxt = spans[idx + 1][0] if idx + 1 < len(spans) else e + 0.4
            t = e + EDGE_PAD_S if nxt - e > 2 * EDGE_PAD_S else (e + nxt) / 2
            detail["moved"] = "after_prev_word"
        else:
            t = s - EDGE_PAD_S
            detail["moved"] = "before_ambiguous_word"

    level = float(db[int(t * 1000 / FRAME_MS)])
    if level >= thr:
        cand = nearest_valid(spans, db, thr, t, max(0, t - SEARCH_S), t + SEARCH_S)
        if cand is not None:
            t = cand
            detail["moved"] = detail.get("moved", "") + "+to_silence"

    tail, head = tail_head(spans, t)
    detail.update(level=round(level, 1), tail=None if tail is None else round(tail, 3),
                  head=None if head is None else round(head, 3))
    ok = (inside_word(spans, t) is None
          and level < thr
          and (tail is None or tail >= MIN_TAIL_S)
          and (head is None or head >= MIN_HEAD_S))
    return ok, t, detail


def round_trip(path, start, end, transcribe):
    """Test 4: transcribe the two sides of a cut and check the words."""
    tmp = "/tmp/_rt.wav"
    subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
                    "-i", path, "-ac", "1", "-ar", "16000", tmp], check=True)
    return normalize(transcribe(tmp))
