from pathlib import Path

from src.config import MODEL_PATH


def test_docker_contract() -> None:
    root = Path(__file__).resolve().parent.parent
    dockerfile = root / "Dockerfile"
    assert dockerfile.is_file()
    assert MODEL_PATH.is_file()
    text = dockerfile.read_text(encoding="utf-8")
    assert "FROM python:3.11-slim" in text
    assert "JWT_SECRET_KEY" not in text
    assert "EXPOSE 8000" in text
