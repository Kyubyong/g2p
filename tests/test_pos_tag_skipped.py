import importlib
import sys
import types
from unittest import mock


def _import_g2p_module():
    if "inflect" not in sys.modules:
        try:
            import inflect  # noqa: F401
        except ImportError:
            fake_inflect = types.ModuleType("inflect")
            fake_inflect.engine = lambda: types.SimpleNamespace(
                number_to_words=lambda n, **kwargs: str(n)
            )
            sys.modules["inflect"] = fake_inflect

    with mock.patch("nltk.data.find", return_value=True), mock.patch("nltk.download"):
        return importlib.import_module("g2p_en.g2p")


def _make_g2p():
    g2p_mod = _import_g2p_module()
    sample_cmu = {
        "hello": [["HH", "AH0", "L", "OW1"]],
        "world": [["W", "ER1", "L", "D"]],
        "i": [["AY1"]],
        "to": [["T", "UW1"]],
        "collect": [["K", "AH0", "L", "EH1", "K", "T"]],
        "the": [["DH", "AH0"]],
    }
    with mock.patch.object(
        g2p_mod, "cmudict", types.SimpleNamespace(dict=lambda: sample_cmu)
    ):
        return g2p_mod, g2p_mod.G2p()


def test_pos_tag_skipped_when_no_homographs():
    g2p_mod, g2p = _make_g2p()

    with mock.patch.object(
        g2p_mod, "pos_tag", side_effect=AssertionError("pos_tag should not be called")
    ) as mocked_pos_tag:
        result = g2p("hello world, activationist")

    mocked_pos_tag.assert_not_called()
    assert result[:11] == ["HH", "AH0", "L", "OW1", " ", "W", "ER1", "L", "D", " ", ","]
    assert len(result) > 11


def test_pos_tag_skipped_on_empty_input():
    g2p_mod, g2p = _make_g2p()

    with mock.patch.object(
        g2p_mod, "pos_tag", side_effect=AssertionError("pos_tag should not be called")
    ) as mocked_pos_tag:
        result = g2p("")

    mocked_pos_tag.assert_not_called()
    assert result == []


def test_pos_tag_used_when_homograph_present():
    g2p_mod, g2p = _make_g2p()
    tagged = [
        ("i", "PRP"),
        ("refuse", "VBP"),
        ("to", "TO"),
        ("collect", "VB"),
        ("the", "DT"),
        ("refuse", "NN"),
        (".", "."),
    ]

    with mock.patch.object(g2p_mod, "pos_tag", return_value=tagged) as mocked_pos_tag:
        result = g2p("I refuse to collect the refuse.")

    mocked_pos_tag.assert_called_once_with(
        ["i", "refuse", "to", "collect", "the", "refuse", "."]
    )
    assert result == [
        "AY1",
        " ",
        "R",
        "IH0",
        "F",
        "Y",
        "UW1",
        "Z",
        " ",
        "T",
        "UW1",
        " ",
        "K",
        "AH0",
        "L",
        "EH1",
        "K",
        "T",
        " ",
        "DH",
        "AH0",
        " ",
        "R",
        "EH1",
        "F",
        "Y",
        "UW2",
        "Z",
        " ",
        ".",
    ]
