import io
import json
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

import pytest

import streamlit_app


def test_api_request_posts_json_to_flask_api():
    response = MagicMock()
    response.read.return_value = b'{"claims":[]}'
    response.__enter__.return_value = response
    response.__exit__.return_value = False

    with patch.object(streamlit_app, "urlopen", return_value=response) as open_url:
        result = streamlit_app._api_request(
            "/api/check",
            method="POST",
            body={"text": "Test claim"},
        )

    request = open_url.call_args.args[0]
    assert request.full_url == f"{streamlit_app.API_BASE_URL}/api/check"
    assert request.method == "POST"
    assert json.loads(request.data) == {"text": "Test claim"}
    assert result == {"claims": []}


def test_api_request_surfaces_flask_validation_errors():
    error = HTTPError(
        f"{streamlit_app.API_BASE_URL}/api/check",
        400,
        "Bad Request",
        {},
        io.BytesIO(b'{"error":"Text must be a string."}'),
    )

    with patch.object(streamlit_app, "urlopen", side_effect=error):
        with pytest.raises(streamlit_app.ApiError, match="Text must be a string"):
            streamlit_app._api_request(
                "/api/check",
                method="POST",
                body={"text": 12},
            )


@pytest.mark.parametrize(
    "value, expected",
    [
        ("https://news.example.test/story", "https://news.example.test/story"),
        ("javascript:alert(1)", None),
        ("https://user:password@news.example.test/story", None),
        ("not a url", None),
    ],
)
def test_safe_url_only_allows_public_http_links(value, expected):
    assert streamlit_app._safe_url(value) == expected
