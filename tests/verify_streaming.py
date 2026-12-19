"""Check streaming defaults, region selection and language settings without API calls."""
import os
from unittest.mock import patch

from bot import gladia_url, recognition, GeminiSTT


def verify():
    for region, host in (("us", "us.api.gladia.io"), ("eu", "eu.api.gladia.io"),
                         ("classic", "api.gladia.io")):
        with patch.dict(os.environ, {"GLADIA_REGION": region}):
            assert gladia_url() == f"https://{host}/v2/live"

    with patch.dict(os.environ, {"GLADIA_REGION": "invalid"}):
        try:
            gladia_url()
        except ValueError:
            pass
        else:
            raise AssertionError("Unexpected region accepted")

    with patch.dict(os.environ, {"GLADIA_API_KEY": "fake"}, clear=True):
        stt = recognition(None)
        assert stt._url == "https://us.api.gladia.io/v2/live"
        settings = stt._prepare_settings()
        assert settings["language_config"] == {"languages": ["ln", "fr"], "code_switching": True}
        assert settings["messages_config"]["receive_partial_transcripts"]
        assert settings["endpointing"] == 0.2
        for ms in (100, 200, 350):
            with patch.dict(os.environ, GLADIA_ENDPOINT_MS=str(ms)):
                assert recognition(None)._prepare_settings()["endpointing"] == ms / 1000
        assert settings["model"] == "solaria-1"
        assert settings["realtime_processing"]["custom_vocabulary"]
        assert not stt._should_interrupt
        os.environ["STT_PROVIDER"] = "gemini"
        assert isinstance(recognition(None), GeminiSTT)
    print("Streaming configuration passed.")


if __name__ == "__main__":
    verify()
