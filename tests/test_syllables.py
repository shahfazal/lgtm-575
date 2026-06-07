from harness.syllables import count_line, is_valid_haiku


def test_acronym_override_counts():
    # the(1) + API(3, override) + leaks(1) + state(1) = 6.
    # pyphen alone would call API 1 and return 4; the override table fires.
    assert count_line("the API leaks state").syllables == 6


def test_unknown_token_flagged():
    # "cnydog" is not a real word; the counter cannot know its syllables, so it
    # must flag it low-confidence rather than silently guess.
    result = count_line("a brown cnydog sits")
    assert "cnydog" in result.low_confidence


def test_valid_haiku_passes():
    # Counts verified against our own counter, not hand-counted: 5 / 7 / 5.
    text = "the fetch_user call\nit leaks memory each retry\nclose the broken stream"
    result = is_valid_haiku(text)
    assert result.valid is True
    assert result.counts == [5, 7, 5]


def test_wrong_syllables_invalid():
    # Our counter reads these lines 5 / 6 / 4 (pyphen undercounts "memory" and
    # "open"), so it is not a 5-7-5 and must be invalid.
    text = "the fetch_user call\nleaks memory each retry\nclose the open stream"
    assert is_valid_haiku(text).valid is False


def test_wrong_line_count_invalid():
    # Not three lines, so not a haiku regardless of syllables.
    assert is_valid_haiku("only two\nlines here").valid is False


def test_trailing_punctuation_does_not_add_syllables():
    # A word-final "s." made pyphen hyphenate scan-s. and count 2; the period is
    # not spoken, so edge punctuation is stripped before counting.
    assert count_line("scans.").syllables == 1
    assert count_line("scans.").syllables == count_line("scans").syllables
    assert count_line("tests.").syllables == 1
    # whole line: "No more wide scans." is 4, not 5.
    assert count_line("No more wide scans.").syllables == 4


def test_trailing_punctuation_clears_spurious_low_confidence():
    # "found." was flagged low-confidence because the period made it an unknown
    # token; stripping the period lets the known-word check recognize it.
    assert count_line("found.").low_confidence == []
