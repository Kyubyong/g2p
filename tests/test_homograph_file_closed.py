import gc
import importlib
import sys
import types
import warnings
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


def test_construct_homograph_dictionary_closes_file():
    g2p_mod = _import_g2p_module()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        homographs = g2p_mod.construct_homograph_dictionary()
        gc.collect()

    resource_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert not resource_warnings, f"Unexpected ResourceWarning: {resource_warnings}"
    assert "refuse" in homographs
