"""Repository-wide Jupyter notebook, README, and requirements validation tests."""

import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
IGNORED_TOP_DIRS = {".git", ".github", "tests", "__pycache__", ".pytest_cache"}


def test_all_notebooks_are_valid_json_with_cells():
    """Tüm .ipynb dosyaları geçerli JSON ve en az bir hücre içermelidir."""
    notebooks = [
        p for p in REPO_ROOT.rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts
    ]
    assert len(notebooks) >= 7

    for nb_path in notebooks:
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert isinstance(data.get("cells"), list) and len(data["cells"]) > 0, (
            f"Geçersiz veya boş notebook: {nb_path}"
        )
        assert "nbformat" in data, f"nbformat eksik: {nb_path}"


def test_subproject_requirements_and_readmes_exist_with_exact_case():
    """Tüm alt projeler standart requirements.txt ve tam büyük harfli README.md dosyalarına sahip olmalıdır."""
    assert any(p.name == "requirements.txt" for p in (REPO_ROOT / "MNIST-Trainable-Denoiser").iterdir())
    assert not any(p.name == "requeriments.txt" for p in (REPO_ROOT / "MNIST-Trainable-Denoiser").iterdir())
    assert (REPO_ROOT / "mnist-digit-diff" / "requirements.txt").exists()
    assert (REPO_ROOT / "AirTouch" / "requirements.txt").exists()

    module_dirs = [
        d for d in REPO_ROOT.iterdir() if d.is_dir() and d.name not in IGNORED_TOP_DIRS
    ]
    assert len(module_dirs) >= 6
    missing = [
        d.name for d in module_dirs if not any(p.name == "README.md" for p in d.iterdir())
    ]
    assert not missing, f"README.md eksik modül klasörleri: {missing}"
