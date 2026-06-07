"""Curation helper for the full teacher pass.

Selects the training-set keepers from data/train_pool_haikus.json and prints,
per faithful row, everything needed to propose a counter-valid syllable trim:
the source issue (anchors to preserve), the current haiku with per-line and
per-word counts, the per-line deficit, and any low-confidence-flagged tokens.

The proposing is done by a human-or-assistant reading this; the form is then
certified by verify() before a fix is accepted. Selection is deterministic.

Usage:
  python -m scripts.curate worklist [START] [COUNT]   # show faithful rows to fix
  python -m scripts.curate verify  INDEX "line1\\nline2\\nline3"  # check a proposed fix
  python -m scripts.curate stats                       # selection summary
"""
import json
import sys

from harness.syllables import count_line, is_valid_haiku

ARTIFACT = "data/train_pool_haikus.json"
TARGETS = [5, 7, 5]
FLOOR = 0.20  # absolute relevance floor (D-008 curation rubric, rule 2)


def _dist(counts):
    return 99 if len(counts) != 3 else sum(abs(c - t) for c, t in zip(counts, TARGETS))


def load():
    return json.load(open(ARTIFACT))


def select(rows):
    """Return (ideal, prime_faithful). ideal kept as-is; prime_faithful are the
    faithful rows within 2 syllables of valid that clear the floor, ranked by
    closest-to-valid then most-relevant (cheapest, most-faithful first)."""
    ideal = [r for r in rows if r["tier"] == "ideal" and r["relevance"] >= FLOOR]
    faithful = [r for r in rows if r["tier"] == "faithful" and r["relevance"] >= FLOOR]
    prime = [r for r in faithful if _dist(is_valid_haiku(r["haiku"]).counts) <= 2]
    prime.sort(key=lambda r: (_dist(is_valid_haiku(r["haiku"]).counts), -r["relevance"]))
    return ideal, prime


def _show(i, r):
    res = is_valid_haiku(r["haiku"])
    print(f"\n[{i}] {r['comment_type']} :: {r['repo_name']}  (rel {r['relevance']:.2f}, "
          f"dist {_dist(res.counts)})")
    print(f"  ISSUE: {r['reviewer_comment']}")
    print("  HAIKU:")
    lines = [ln for ln in r["haiku"].splitlines() if ln.strip()]
    for pos, ln in enumerate(lines):
        c = count_line(ln).syllables
        tgt = TARGETS[pos] if pos < len(TARGETS) else "?"  # target by POSITION, not value
        mark = "ok" if c == tgt else f"-> {tgt}"
        words = "  ".join(f"{w}={count_line(w).syllables}" for w in ln.split())
        print(f"    {c} ({mark})  {ln}")
        print(f"          {words}")
    if res.low_confidence:
        print(f"  FLAGGED: {res.low_confidence}")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "stats"
    rows = load()
    ideal, prime = select(rows)

    if cmd == "stats":
        print(f"ideal (keep as-is): {len(ideal)}")
        print(f"prime faithful (dist<=2, clears floor): {len(prime)}")
        print(f"  available pairs if all prime fixed: {len(ideal) + len(prime)}")
        return

    if cmd == "worklist":
        start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        count = int(sys.argv[3]) if len(sys.argv) > 3 else 8
        print(f"=== faithful rows {start}..{start + count - 1} of {len(prime)} ===")
        for i in range(start, min(start + count, len(prime))):
            _show(i, prime[i])
        return

    if cmd == "verify":
        idx = int(sys.argv[2])
        new = sys.argv[3].replace("\\n", "\n")
        res = is_valid_haiku(new)
        print(f"proposed for [{idx}]:")
        print(f"  counts {res.counts}  valid {res.valid}  flagged {res.low_confidence}")
        print(f"  original issue: {prime[idx]['reviewer_comment']}")
        return

    if cmd == "assemble":
        assemble(rows, ideal, prime)
        return


# fields carried into the training set (the rest are pass-time bookkeeping)
_PAIR_FIELDS = ("before_code", "after_code", "diff_context", "reviewer_comment",
                "comment_type", "repo_name", "file_path")
OUT = "data/training_set.json"


def assemble(rows, ideal, prime):
    """Build the training set from the recorded curation decisions and
    re-certify every pair with the harness (rule 4 of the D-008 rubric):
    is_valid_haiku must pass, and the FINAL haiku's relevance to its source must
    clear the floor. Ideal haikus are unchanged, so their stored relevance
    holds; fixed haikus are re-measured because the trim changed words."""
    from harness.overlap import similarity

    decisions = json.load(open("data/curation_decisions.json"))
    out = []

    # ideal: kept as-is (stored relevance is still valid since the text is unchanged)
    for r in ideal:
        assert is_valid_haiku(r["haiku"]).valid, f"ideal not valid: {r['repo_name']}"
        assert r["relevance"] >= FLOOR
        out.append({**{k: r[k] for k in _PAIR_FIELDS}, "haiku": r["haiku"],
                    "source": "ideal", "relevance": round(r["relevance"], 3)})

    # fixed: re-verify form AND re-measure relevance on the edited haiku
    for k, v in decisions.items():
        if v["decision"] != "fix":
            continue
        r = prime[int(k)]
        haiku = v["haiku"]
        assert is_valid_haiku(haiku).valid, f"fixed not valid: {k}"
        rel = similarity(haiku, r["reviewer_comment"])
        assert rel >= FLOOR, f"fixed below floor after edit: {k} rel={rel:.3f}"
        out.append({**{k2: r[k2] for k2 in _PAIR_FIELDS}, "haiku": haiku,
                    "source": "fixed", "relevance": round(rel, 3),
                    "original_haiku": r["haiku"]})

    json.dump(out, open(OUT, "w"), indent=2)

    from collections import Counter
    cats = Counter(p["comment_type"] for p in out)
    src = Counter(p["source"] for p in out)
    print(f"wrote {len(out)} pairs to {OUT}")
    print(f"  source: {dict(src)}")
    print(f"  category: " + ", ".join(f"{c}={cats[c]}" for c in
          ['bug', 'security', 'performance', 'refactor', 'suggestion']))
    print(f"  all valid 5-7-5: True; all clear {FLOOR} relevance floor: True (asserted)")
    fixed_rels = [p["relevance"] for p in out if p["source"] == "fixed"]
    print(f"  fixed-haiku relevance after edit: min {min(fixed_rels):.3f}, "
          f"mean {sum(fixed_rels)/len(fixed_rels):.3f}")


if __name__ == "__main__":
    main()
