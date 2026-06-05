# Findings

A running log of results the harness surfaced that a loss curve or a human skim
would not. These are the raw material for the blog post. Each entry is dated and
self-contained.

## Finding 1: the teacher preserves the issue but cannot hold the form (0 of 20 valid)

Date: 2026-06-03

### What we did

Ran the teacher model (Qwen3-30B-A3B-Instruct-2507) on a 20-row probe set of real
Python code reviews, one row per teacher call, asking it to distill each human
review comment into a 5-7-5 haiku that preserves the specific issue. Then ran the
syllable-validity checker (metric 1) over the 20 outputs. Greedy decoding, so the
result is reproducible. Total cost: about two dollars and twenty minutes.

### Result

**0 of 20 outputs were valid 5-7-5.** Per-line syllable counts ran from 4 to 13
against a 5-7-5 target. Not one cleared the form.

But the two halves of the task got opposite grades:

- **Form: total failure (0 percent).** The model does not reliably count
  syllables, so it produced three-line summaries, not haiku.
- **Content: strong.** Most outputs correctly captured the specific issue the
  human reviewer raised. By the curation rule that actually gates the data (does
  the haiku preserve the issue; a syllable miss is editable, not a drop), only
  about three of the twenty lost or rambled the issue. On issue preservation the
  teacher clears the bar comfortably; on syllable form it fails completely.

Two examples make the split concrete:

Issue nailed, form broken (counts 6 / 8 / 5):

```
Using list indexing
triggers a copy—watch performance
`geoms_T[geom.idx]`
```

Issue lost, expanded into documentation instead of compressed (counts 7 / 11 / 11):

```
Sorted: true to sort by key
Sort key defaults to "name", can be id, date, tags
List order changes only if sorted is True
```

### Why it matters

Read the twenty outputs with your eyes and they look like reasonable little
code-review poems. A naive pipeline ships them and never knows. The deterministic
checker says none of them are valid. "Looks right, is not" is the whole argument
for measuring format-constrained generation instead of trusting it: the surface
reads fine, the measured form is wrong, and only a deterministic check catches the
gap. The model cannot reliably count its own syllables, which is exactly the
capability the format demands. The failure is not a bug to fix; it is the thesis,
observed on day one of generation, quantified.

### Secondary observations

- The model ignored the instruction to use at most one code identifier; some
  outputs used three.
- It used em-dashes and ampersands, which are not haiku-friendly.
- The checker's low-confidence flag correctly surfaced those tokens (the
  em-dashes, the ampersands, and every backtick identifier), which is the flag
  mechanism doing its job on real data.

### Implication and next step

Raw teacher drafts are not usable as training data: zero percent hold the form,
so every pair would need heavy hand-fixing, which crosses from curating into
authoring. A stricter prompt is unlikely to fix this, because counting is the
model's blind spot, not a matter of phrasing.

The planned fix is a generate-check-revise loop. The teacher drafts a candidate;
the deterministic syllable checker scores each line; the failing lines and their
real counts are fed back ("line 1 is 8 syllables, make it 5") for revision. The
deterministic component that can count steers the stochastic component that
cannot. This makes the syllable metric the engine of data generation, not just a
scorer. Open risk: it depends on the model being able to revise toward a target
count when handed the number, which is not yet proven.

## Finding 2: the loop teaches form, with no SFT and no RL

Date: 2026-06-03

We built the generate-check-revise loop. Per row: the teacher drafts a haiku; the
syllable checker scores each line; the failing lines and their real counts are fed
back surgically ("line 1 is 8, keep line 2, fix line 3 to 5"); the model revises;
cap of three rounds; keep the closest attempt if it never converges. It runs in
one Modal container, greedy decoding, about 50 lines, no fine-tuning of any kind.

Result on the 20-row probe: valid 5-7-5 went from 0 to 5. The rows that did not
converge are mostly off by a single syllable with the issue intact, so roughly 17
of 20 are one trim from valid. The deeper finding is the off-by-one oscillation:
even handed the exact count, the model gets close and cannot reliably close the
last syllable (6, then 5, then 4, then 6 again). The deterministic checker can
measure the gap perfectly and cannot install the capability to close it; a human
handles the last mile. The eval stopped being only a judge and became a teacher.

## Finding 3: measuring relevance, and the measure overruling the frontier model

Date: 2026-06-03

Metric #3 (embedding cosine of haiku vs source review, with a shuffled-pair floor)
validated cleanly: real-pair mean 0.517, shuffle floor 0.091, gap 0.426. The
shared-code-vocabulary trap we feared did not materialize (the floor is near
zero), and we know that because we built the floor to measure it instead of
assuming.

Then the result that is the project in one number. The assistant (a frontier
model) had eyeballed the looped haikus and judged "relevance held." The measure
disagreed. Mean similarity to the source review fell from 0.589 (first draft) to
0.517 (after the loop); the worst rows fell about 0.25 (row 1: 0.77 to 0.52). The
revision loop, chasing 5-7-5, measurably eroded fidelity to the source on about
half the rows. Fifty lines of declarative code corrected the confident gut of a
30B-class judge. The thesis demonstrated on the analyst, not the artifact.

The mechanism is visible in the text. Relevance survives when the haiku keeps its
anchor terms (identifiers, key nouns) and trims only filler; it drops when the
syllable squeeze forces paraphrasing the substance, because there is no filler
left. Row 17 kept `api_key` and `x-oasst-user` and held at 0.85; row 1 had one
anchor and generic words, paraphrased them to fit, and fell to 0.52. A tension
surfaced: the anchors that preserve meaning are exactly the backtick identifiers
the one-identifier rule wants to limit.

It is erosion, not collapse: the finals at 0.52 still sit far above the 0.09
floor, still clearly on their issue. The full measured tradeoff: the loop buys
form (0 to 5 valid, about 17 curatable) at a content cost (mean relevance down
0.07, worst rows down 0.25). Honesty caveat: the "10 of 20 dropped" count depends
on a 0.05 threshold knob; the robust facts are the mean drop and the handful of
large, unambiguous ones.

Open: metric #4 (catching on-topic-but-degraded haiku) is weakened as a need,
because metric #3 already caught row 15's repetition as a relevance drop (0.42 to
0.28).

## Finding 4: the category metric is the soft one, and the harness says so

Date: 2026-06-04

Metric #2: a zero-shot classifier (bart-large-mnli) reads each haiku's category,
compares it to the source review's comment_type, and scores the set with macro-F1
against a majority-class baseline (headline on the 4 collapsed classes).

On the 20-row probe: classifier macro-F1 0.376, majority baseline 0.143, gap
+0.233. The positive gap is the trustworthy part, the classifier reads real
signal and beats "always guess the majority class." But 0.376 absolute is weak,
and the confusion matrix shows why: a sparse diagonal and a "suggestion" sink,
terse generic haikus fall into suggestion (performance to suggestion, 3 of 4). The
76%-suggestion skew reappears at the classification level, not just at sampling.

The number stays soft, and cannot be fixed at this stage, because of the
conflation D-004 predicted. A disagreement between classifier and source label can
be (1) the haiku genuinely lost the category, (2) bart-mnli unable to read a
category from 17 syllables, or (3) the source label itself being noisy
(machine-assigned). Concrete case: row 15 (source-labeled performance: "Inline the
install / no extra code just run it / ...") was classified suggestion, and the
classifier may be more right than the source there. When two noisy processes
disagree, the number cannot say who is wrong.

So across the three metrics: #1 (form) is crisp, #3 (relevance) is strong and
validated, #2 (category) is the soft one, and the harness is honest about it. It
reports the gap over baseline and names the conflation instead of dressing 0.376
up as accuracy. The real metric #2 needs the planned 100 hand-labeled held-out
examples to give a human anchor; until then it is the honest-negative metric.
Calibrated honesty across all three, three different and openly-stated confidence
levels, is the thesis.

## Finding 5: the relevance-aware loop, a strict win

Date: 2026-06-04

v1 traded meaning for form (Finding 3). v2 adds a second deterministic check: a
revision is accepted only when it is valid 5-7-5 AND has not drifted from the
source review (relevance within 0.05 of the draft). Two deterministic checkers
now steer the model, on form and on meaning, both running in-container.

On the same 20-row probe: valid 5-7-5 stayed 5/20 (the model's counting ceiling
is unchanged), but relevance went UP, mean 0.589 (draft) to 0.626 (final), 0/20
drifted, the validity gap widened to 0.538. Tiers: 5 ideal (valid and faithful),
15 faithful drafts (relevance kept, form left for a human). Zero valid-but-drifted
haiku, the v1 failure mode, eliminated by design.

The conclusion: the second guardrail did not raise the auto-valid ceiling (~25%,
the model still cannot reliably count), but it made every output faithful instead
of drifted. v2 is the data-generation tool: run it, take the ideal pairs, and
form-fix the faithful drafts by hand (keep the anchors, trim the filler). Nothing
drifted ever enters the training set. The tier ranking was then flipped so
faithfulness always beats form even in the fallback, a faithful-invalid haiku is
kept over a valid-but-drifted one, because the former is cheap to finish and the
latter is bad training data.
