from typer.testing import CliRunner

from legal_rag import __version__
from legal_rag.cli import app
from legal_rag.config import get_settings


def test_version_command():
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_settings_defaults():
    s = get_settings()
    assert s.rrf_k == 60
    assert s.llm_provider == "ollama"
