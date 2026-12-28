"""摘要选段的测试，正文都是编的。"""
import time

from benchmarks.browsecomp_plus.snippet import PASSAGE_CHARS, best_excerpt, best_start

FILLER = "nothing to see here " * 1000


def test_passage_deep_in_the_document_is_found_and_marked():
    text = "---\ntitle: Old Index\ndate: 2020\n---\n" + FILLER + "The purple zebra visited Atlantis in winter. " + FILLER
    excerpt = best_excerpt(text, '"purple zebra" Atlantis')
    label, body = excerpt.split("\n", 1)
    start = best_start(text, "purple zebra Atlantis")
    assert label == '[Excerpt of "Old Index", not the beginning of the document]'
    assert text[start:].startswith(body) and "purple zebra visited Atlantis" in body[:PASSAGE_CHARS]
    assert not text[start - 1].isalnum()


def test_rare_words_outweigh_common_ones():
    text = "report " * 3000 + "zebra report " + "report " * 3000
    start = best_start(text, "report zebra")
    assert start <= text.index("zebra") < start + PASSAGE_CHARS


def test_opening_is_kept_when_nothing_matches_or_it_matches_best():
    for text, query in [(FILLER, "zebra"), (FILLER, "the of"), (FILLER, ""), ("short zebra", "zebra"), ("zebra " + FILLER, "zebra")]:
        assert best_excerpt(text, query) == text


def test_only_whole_words_count():
    text = FILLER + "zebras " + FILLER + "zebra " + FILLER
    start = best_start(text, "zebra")
    assert start <= text.index("zebra ") < start + PASSAGE_CHARS


def test_match_at_the_very_end():
    text = FILLER + "zebra"
    start = best_start(text, "zebra")
    assert start <= text.index("zebra") < start + PASSAGE_CHARS


def test_very_long_document_is_fast():
    text = "some ordinary words about a river and a town " * 220_000 + "zebra"
    started = time.perf_counter()
    assert best_start(text, "zebra castle quartet") > 0
    assert time.perf_counter() - started < 2
