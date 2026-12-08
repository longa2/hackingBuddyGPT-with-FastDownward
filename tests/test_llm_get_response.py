import unittest
from unittest.mock import MagicMock, patch

from hackingBuddyGPT.capabilities.http_request import HTTPRequest
from hackingBuddyGPT.utils.llm import LiteLLM


def _fake_response():
    resp = MagicMock()
    resp.choices[0].message.content = "hi"
    resp.choices[0].message.tool_calls = None
    resp.choices[0].message.reasoning_content = None
    resp.choices[0].finish_reason = "stop"
    resp.usage.prompt_tokens = 1
    resp.usage.completion_tokens = 1
    resp.usage.completion_tokens_details = None
    resp.model = "gpt-4o"
    return resp


class TestGetResponseToolChoice(unittest.TestCase):
    def setUp(self):
        self.llm = LiteLLM(api_key="k", model="gpt-4o", context_size=8192)
        self.captured = {}

        def fake_raw(messages, *, tools=None, tool_choice=None):
            self.captured["tools"] = tools
            self.captured["tool_choice"] = tool_choice
            return _fake_response()

        self.llm.raw_completion = fake_raw

    def test_tool_choice_forwarded_when_capabilities_present(self):
        caps = {"http_request": HTTPRequest("http://h")}
        with patch("litellm.completion_cost", return_value=0.0):
            self.llm.get_response([{"role": "user", "content": "x"}], capabilities=caps, tool_choice="required")
        self.assertIsNotNone(self.captured["tools"])
        self.assertEqual(self.captured["tool_choice"], "required")

    def test_tool_choice_ignored_without_tools(self):
        # No capabilities -> no tools -> a stray tool_choice must not reach the API.
        with patch("litellm.completion_cost", return_value=0.0):
            self.llm.get_response([{"role": "user", "content": "x"}], tool_choice="required")
        self.assertIsNone(self.captured["tools"])
        self.assertIsNone(self.captured["tool_choice"])


if __name__ == "__main__":
    unittest.main()


class TestApiBaseForwarding(unittest.TestCase):
    """Regression: a custom --llm.api_base must reach litellm (OpenAI-compatible gateways such as
    FreeToken, local servers, …); the OpenRouter default must NOT be forwarded, because litellm
    routes OpenRouter itself and the bare default points at the wrong path."""

    def _capture_completion_kwargs(self, **llm_kwargs):
        captured = {}

        def fake_completion(**kwargs):
            captured.update(kwargs)
            return _fake_response()

        llm = LiteLLM(**llm_kwargs)
        llm.init()
        with patch("litellm.completion", side_effect=fake_completion), patch(
            "litellm.completion_cost", return_value=0.0
        ):
            llm.get_response("hello")
        return captured

    def test_custom_api_base_is_forwarded(self):
        captured = self._capture_completion_kwargs(
            api_key="freetoken-key", model="openai/gpt-oss-20b", context_size=128000,
            api_base="https://freetoken.example/v1",
        )
        self.assertEqual(captured.get("api_base"), "https://freetoken.example/v1")

    def test_default_openrouter_base_is_not_forwarded(self):
        captured = self._capture_completion_kwargs(
            api_key="k", model="openrouter/anthropic/claude-3.5-sonnet", context_size=16385,
        )
        self.assertNotIn("api_base", captured)
