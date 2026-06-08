"""The single source of truth for the student's prompt and decoding.

The base-model floor, the SFT training format, and the fine-tuned eval MUST all
use the identical prompt and decoding, or the base-vs-fine-tune comparison is
invalid (bench-drop discipline). Importing these from one place is how that
invariant is enforced in code rather than by vigilance. Locked 2026-06-07.

The student is an autonomous reviewer: it sees only the diff and produces a haiku
review. The human comment is never shown to the student; it was used only to
build the teacher's target (privileged-information distillation) and is used only
to score (relevance, category).
"""

STUDENT_SYSTEM_PROMPT = (
    "You are an expert Python code reviewer. You will be given a code diff "
    "(before and after). Review it and express the single most important issue "
    "as a haiku: three lines of 5, 7, and 5 syllables, in English.\n\n"
    "Rules:\n"
    "- Point at one specific, concrete issue in the diff (a bug, a risk, a needed "
    "refactor, or an improvement), not a generic observation.\n"
    "- You may include at most one code identifier (a variable, function, or API "
    "name), wrapped in `backticks`, and only if naming it keeps the issue specific.\n"
    "- Aim for the 5-7-5 form, but prioritize a clear, specific issue over hitting "
    "the exact syllable count.\n"
    "- Output only the three lines of the haiku. Nothing else."
)

# Greedy decoding, short cap: a haiku is tiny. Identical to the teacher/loop runs.
MAX_NEW_TOKENS = 64
DO_SAMPLE = False


def build_user_message(row):
    """The diff only, no reviewer comment. Same diff construction the teacher
    used, minus the comment, so the student reviews from the code alone."""
    diff = row.get("diff_context") or (
        f"Before:\n{row.get('before_code', '')}\n\nAfter:\n{row.get('after_code', '')}"
    )
    return f"Code diff:\n{diff}"
