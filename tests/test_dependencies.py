import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _extract_install_requires(setup_py: Path) -> list[str]:
    tree = ast.parse(setup_py.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "setup"
        ):
            for kw in node.keywords:
                if kw.arg == "install_requires":
                    return ast.literal_eval(kw.value)
    raise AssertionError("install_requires not found in setup.py")


def test_setup_excludes_unused_distance_dependency():
    install_requires = _extract_install_requires(REPO_ROOT / "setup.py")
    package_names = [
        req.split(">=")[0].split("==")[0].split("<")[0].strip().lower()
        for req in install_requires
    ]
    assert "distance" not in package_names


def test_g2p_en_does_not_import_distance():
    for py_file in (REPO_ROOT / "g2p_en").glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "distance", py_file
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] != "distance", py_file


def test_readmes_do_not_list_distance_dependency():
    for readme_name in ("README.md", "README.rst"):
        content = (REPO_ROOT / readme_name).read_text(encoding="utf-8")
        assert "Distance >=" not in content
