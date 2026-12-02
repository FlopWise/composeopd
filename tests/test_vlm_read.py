import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "sd3"))
from vlm_read import edit_distance, ranks, read_score, target_of  # noqa: E402


def test_target_matches_the_ocr_reward():
    assert target_of('A ring with "Forever Yours" etched') == "foreveryours"
    assert target_of("no quotes here") == ""


def test_read_score():
    assert read_score("FOREVER\nYours", "foreveryours") == 1.0
    assert read_score("a sign: Forever Yours!", "foreveryours") == 1.0  # the target inside longer text counts in full
    assert read_score("NONE", "foreveryours") < 0.3
    assert read_score("foreveryour", "foreveryours") == 1 - 1 / 12
    assert read_score("x" * 100, "ab") == 0.0  # floored at 0


def test_edit_distance_and_ranks():
    assert edit_distance("kitten", "sitting") == 3 and edit_distance("", "ab") == 2
    assert list(ranks([1, 1, 2])) == [0.5, 0.5, 2.0]


def test_spill_detection():
    from vlm_spill import has_text, spills

    assert not has_text("NONE") and not has_text("no text") and has_text("EXIT")
    assert spills("TEDDY BEAR", "a photo of a dog right of a teddy bear")
    assert not spills("EXIT", "a photo of a dog right of a teddy bear")
    assert not spills("NONE", "a photo of a dog")
    assert not spills("PHOTO", "a photo of a dog")  # a stop word
