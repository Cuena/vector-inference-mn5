"""Exercise the shipped request examples without network or inference."""

import runpy
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


EXAMPLES_ROOT = Path(__file__).resolve().parents[3] / "examples"
PYTHON_EXAMPLES = sorted(EXAMPLES_ROOT.glob("inference/**/*.py"))


@pytest.mark.parametrize("example", PYTHON_EXAMPLES, ids=lambda path: path.stem)
@pytest.mark.parametrize("explicit_model", [None, "selected-model"])
def test_request_example_uses_tunnel_and_served_model(
    example: Path, explicit_model: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Examples honor connection settings and discover only when needed."""
    monkeypatch.setenv("VEC_INF_BASE_URL", "http://127.0.0.1:5679/v1")
    monkeypatch.setenv("VEC_INF_API_KEY", "test-key")
    if explicit_model:
        monkeypatch.setenv("VEC_INF_MODEL", explicit_model)
    else:
        monkeypatch.delenv("VEC_INF_MODEL", raising=False)
    client = MagicMock()
    client.models.list.return_value.data[0].id = "served-model"

    with patch("openai.OpenAI", return_value=client) as factory:
        runpy.run_path(str(example))

    factory.assert_called_once_with(
        base_url="http://127.0.0.1:5679/v1", api_key="test-key"
    )
    if explicit_model:
        client.models.list.assert_not_called()
    else:
        client.models.list.assert_called_once_with()
    requests = [call for call in client.mock_calls if call[0].endswith(".create")]
    assert len(requests) == 1
    assert requests[0].kwargs["model"] == (explicit_model or "served-model")
