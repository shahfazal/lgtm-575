"""Metric #1: syllable validity for 5-7-5 haiku.

Counter definition: pyphen, plus snake_case identifier decomposition, plus an
acronym override table. This is not ground-truth syllables; the counter's
agreement with human counting is measured separately on a calibration set and
reported. A low-confidence flag annotates tokens the counter does not
recognize, but validity stays a clean binary.
"""
import string
from dataclasses import dataclass, field
from wordfreq import zipf_frequency

import pyphen

# Punctuation to strip from a token's edges before counting. None of it is
# spoken, and leaving it attached made pyphen hyphenate a word-final "s." as its
# own chunk (scans. -> scan-s. -> 2). Underscore is excluded so the snake_case
# decomposition below still sees its separators. Edges only: internal dots in
# self.y_axis are preserved.
_EDGE_PUNCT = string.punctuation.replace("_", "") + "—–…“”‘’"

# Acronym / abbreviation overrides. pyphen is a hyphenator, not a syllable
# counter, and counts these as 1 (api -> 1, spoken 3). Seed list grows from
# the calibration pass as flagged tokens get reviewed.
ACRONYMS = {
    "api": 3, "url": 3, "id": 2, "io": 2, "db": 2, "cli": 3,
    "sql": 3, "json": 2, "html": 2, "css": 3, "uri": 3,
}

_DIC = pyphen.Pyphen(lang="en_US")


def _pyphen_count(word: str) -> int:
    """Syllable estimate from pyphen: hyphen boundaries plus one."""
    return _DIC.inserted(word).count("-") + 1

def _is_known_word(word: str) -> bool:
    """Returns if this is a known english word"""
    return zipf_frequency(word, "en") > 0

@dataclass
class LineCount:
    syllables: int
    low_confidence: list = field(default_factory=list)  # tokens we did not recognize


@dataclass
class HaikuResult:
    line_counts: list          # list[LineCount], one per haiku line
    valid: bool          # 5-7-5 on best-guess counts

    @property
    def counts(self):
        return [lc.syllables for lc in self.line_counts]

    @property
    def low_confidence(self):
        return [t for lc in self.line_counts for t in lc.low_confidence]


def count_line(line: str) -> LineCount:
    """Count spoken syllables in one haiku line.

    Tokenizes on whitespace. For each token: a snake_case identifier is split
    on '_' and each part counted by the same rule a standalone token gets (the
    acronym override table first, then pyphen); a known acronym is taken from the
    override table; anything else is counted with pyphen and, if it is not a
    known English word, flagged as low-confidence (the best-guess count is still
    included in the total).
    """
    total = 0
    flagged = []
    tokens = line.split()
    for token in tokens:
        token = token.strip(_EDGE_PUNCT)
        if not token:
            continue  # token was pure punctuation (a lone dash, an ellipsis)
        if "_" in token:
            sn_split = token.split("_")
            for sn in sn_split:
                # D-013 fix: a part that is a known acronym (api_key -> api) must
                # use the override table, or it is silently undercounted (api -> 1
                # via pyphen instead of 3). Standalone tokens already do this; the
                # snake_case branch used to skip it.
                total += ACRONYMS[sn.lower()] if sn.lower() in ACRONYMS else _pyphen_count(sn)
        elif token.lower() in ACRONYMS:
            total += ACRONYMS[token.lower()]
        else:
            total += _pyphen_count(token)
            if not _is_known_word(token):
                flagged.append(token)

    return LineCount(total, flagged)


def is_valid_haiku(text: str) -> HaikuResult:
    """Split text into non-blank lines, count each, and check for 5-7-5.

    Valid only when there are exactly three lines whose syllable counts are
    [5, 7, 5], computed on best-guess counts.
    """
    lines = [ln for ln in text.splitlines() if ln.strip()]
    line_counts = [count_line(ln) for ln in lines]
    valid = len(lines) == 3 and [lc.syllables for lc in line_counts] == [5, 7, 5]
    return HaikuResult(line_counts, valid)