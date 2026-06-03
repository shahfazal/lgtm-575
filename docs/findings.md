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
