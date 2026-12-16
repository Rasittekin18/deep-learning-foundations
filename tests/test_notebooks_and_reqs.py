"""Repository-wide Jupyter notebook & requirements validation tests."""

import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_all_notebooks_are_valid_json_with_cells():
    """Tüm .ipynb dosyaları geçerli JSON ve en az bir hücre içermelidir."""
    notebooks = list(REPO_ROOT.rglob("*.ipynb"))
    assert len(notebooks) >= 7

    for nb_path in notebooks:
        if ".ipynb_checkpoints" in nb_path.parts:
            continue
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert isinstance(data.get("cells"), list) and len(data["cells"]) > 0, (
            f"Geçersiz veya boş notebook: {nb_path}"
        )
        assert "nbformat" in data, f"nbformat eksik: {nb_path}"


def test_subproject_requirements_files_exist_with_standard_names():
    """Tüm alt projeler standart requirements.txt adına sahip olmalıdır."""
    assert (REPO_ROOT / "MNIST-Trainable-Denoiser" / "requirements.txt").exists()
    assert not (REPO_ROOT / "MNIST-Trainable-Denoiser" / "requeriments.txt").exists()
    assert (REPO_ROOT / "mnist-digit-diff" / "requirements.txt").exists()
    assert (REPO_ROOT / "AirTouch" / "requirements.txt").exists()
