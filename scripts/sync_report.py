#!/usr/bin/env python3
"""
Make report.csv say what round_trip.csv found.

report.csv is written by align_surah.py before the round-trip exists, so a boundary
can sit there as PASS while roundtrip.json says passed:false - two reports disagreeing
about the same cut, and the reader trusts the wrong one.

    python3 scripts/sync_report.py --out 078
    python3 scripts/sync_report.py --out 078 --dry-run

Rules:
  round-trip REVIEW / unverified_inside_gap -> report.csv REVIEW, with the reason
  round-trip PASS_ACOUSTIC                  -> report.csv PASS_ACOUSTIC, with the reason
  round-trip PASS_MAWSUL_HEAD/_JOINED/_END  -> report.csv keeps that status
  round-trip OK / PASS / MAWSUL             -> report.csv PASS (a clean cut)
A row whose status is REVIEW or PASS_ACOUSTIC always carries a note saying why.
"""

import argparse
import csv
import json
import os
import sys

BAD = ("REVIEW", "unverified_inside_gap")
ACOUSTIC = ("PASS_ACOUSTIC",)
SPECIAL = ("PASS_MAWSUL_HEAD", "PASS_MAWSUL_HEAD_JOINED", "PASS_MAWSUL_END")
CLEAN = ("OK", "PASS", "MAWSUL", "PASS_TIGHT")


def sync(out_dir, dry_run=False):
    rp = os.path.join(out_dir, "report.csv")
    tp = os.path.join(out_dir, "roundtrip.csv")
    if not (os.path.exists(rp) and os.path.exists(tp)):
        return None
    rows = list(csv.DictReader(open(rp, encoding="utf-8")))
    fields = list(rows[0].keys()) if rows else ["boundary", "time", "status", "note"]
    for f in ("status", "note"):
        if f not in fields:
            fields.append(f)
    trip = {}
    for r in csv.DictReader(open(tp, encoding="utf-8")):
        trip[str(r.get("boundary"))] = r
    changed = []
    for r in rows:
        b = str(r.get("boundary"))
        t = trip.get(b)
        if t is None:
            continue
        res = (t.get("result") or "").strip()
        old = (r.get("status") or "").strip()
        note = (t.get("note") or "").strip()
        new = None
        if res in BAD and old != "REVIEW" and old != "MAWSUL":
            new = "REVIEW"
            note = note or "round-trip failed"
        elif res in ACOUSTIC and old in ("PASS", ""):
            new = "PASS_ACOUSTIC"
            note = note or "cut in verified silence"
        elif res in SPECIAL and old in ("PASS", ""):
            new = res
            note = note or "boundary judged on audio"
        if new is None:
            continue
        changed.append((b, old, new, note))
        r["status"] = new
        r["note"] = note
    if changed and not dry_run:
        with open(rp, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    return changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    ch = sync(args.out, args.dry_run)
    if ch is None:
        print("%s: needs both report.csv and roundtrip.csv" % args.out)
        return 0
    print("%s: %d row(s) %s" % (args.out, len(ch), "would change" if args.dry_run else "changed"))
    for b, old, new, note in ch:
        print("   boundary %s: %s -> %s (%s)" % (b, old or "-", new, note[:70]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
