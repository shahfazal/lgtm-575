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
