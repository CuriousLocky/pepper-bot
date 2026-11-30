import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from pepperbot.config import Config
from pepperbot.providers.base import ChatMessage, ChatRequest
from pepperbot.providers.factory import create_chat_provider, create_tool_provider
from pepperbot.providers.anthropic_chat import AnthropicChatProvider
from pepperbot.providers.openai_chat import OpenAIChatCompletionsProvider


def test_api_provider_inheritance_and_tool_override(monkeypatch):
    config = Config(
        bot={"token": "test"},
        api={"provider": "anthropic", "url": "https://claude.invalid", "key": "claude-key", "model": "claude"},
    )
    for provider in [create_chat_provider(config), create_tool_provider(config)]:
        assert isinstance(provider, AnthropicChatProvider)
        assert provider.client.api_key == "claude-key"
        assert str(provider.client.base_url).rstrip("/") == "https://claude.invalid"
    assert config.tool_model_name() == config.chat_model() == "claude"
    assert config.embedding_api_key() == config.embedding_api_url() == ""

    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    config.tool_model.provider = "openai_chat"
    tool = create_tool_provider(config)
    assert isinstance(tool, OpenAIChatCompletionsProvider)
    assert tool.client.api_key == "openai-key"
    assert config.tool_model_name() == "gpt-4o-mini"


def test_tool_provider_independent_of_chat_override():
    config = Config(
        bot={"token": "test"},
        api={"url": "https://openai.invalid/v1", "key": "openai-key", "model": "gpt"},
        chat_backend={"provider": "anthropic", "api_key": "chat-key", "model": "claude"},
    )
    tool = create_tool_provider(config)
    assert isinstance(tool, OpenAIChatCompletionsProvider)
    assert tool.client.api_key == "openai-key"
    config.tool_model.provider = "anthropic"
    config.tool_model.api_key = "tool-key"
    tool = create_tool_provider(config)
    assert isinstance(tool, AnthropicChatProvider)
    assert tool.client.api_key == "tool-key"
    assert tool.config.chat_backend.prompt_caching
    assert config.tool_model_name() == "claude"


@pytest.mark.parametrize("factory,api_stream,chat_stream,tool_stream", [
    (create_tool_provider, False, True, None),
    (create_tool_provider, True, True, False),
    (create_chat_provider, True, False, True),
])
def test_non_streaming_inheritance_and_override(factory, api_stream, chat_stream, tool_stream):
    config = Config(
        bot={"token": "test"},
        api={"provider": "anthropic", "url": "", "key": "test", "model": "claude", "stream": api_stream},
        chat_backend={"stream": chat_stream},
        tool_model={"stream": tool_stream},
    )
    request = ChatRequest("claude", [ChatMessage("user", "question")], max_tokens=64)
    provider = factory(config)
    provider.client.messages.stream = MagicMock(side_effect=AssertionError("unexpected stream"))
    provider.client.messages.create = AsyncMock(return_value=SimpleNamespace(
        content=[SimpleNamespace(type="text", text="answer")], stop_reason="end_turn",
    ))
    assert asyncio.run(provider.complete(request)).text == "answer"
    assert provider.client.messages.create.await_args.kwargs["cache_control"] == {"type": "ephemeral"}


def test_anthropic_cached_tool_round_trip():
    config = Config(
        bot={"token": "test"},
        api={"url": "https://example.invalid", "key": "other", "model": "other"},
        chat_backend={"provider": "anthropic", "api_key": "test", "model": "claude"},
    )
    provider = create_chat_provider(config)
    stream = AsyncMock()
    stream.get_final_message.return_value = SimpleNamespace(
        content=[
            SimpleNamespace(type="text", text="Checking"),
            SimpleNamespace(type="tool_use", id="call1", name="lookup", input={"id": 1}),
        ],
        stop_reason="tool_use",
    )
    manager = MagicMock()
    manager.__aenter__.return_value = stream
    provider.client.messages.stream = MagicMock(return_value=manager)
    schema = {"type": "object", "properties": {"id": {"type": "integer"}}}
    request = ChatRequest(
        model=config.chat_model(),
        max_tokens=32768,
        messages=[ChatMessage("system", "persona"), ChatMessage("user", "question")],
        tools=[{"type": "function", "function": {"name": "lookup", "parameters": schema}}],
    )
    result = asyncio.run(provider.complete(request))
    payload = provider.client.messages.stream.call_args.kwargs
    assert payload["max_tokens"] == 32768
    assert payload["system"] == [{"type": "text", "text": "persona", "cache_control": {"type": "ephemeral"}}]
    assert payload["cache_control"] == {"type": "ephemeral"}
    assert payload["tools"][0]["input_schema"] == schema
    assert result.text == "Checking"
    assert result.tool_calls[0].arguments == {"id": 1}

    request.messages.extend([
        ChatMessage(**result.assistant_message),
        ChatMessage("tool", [{"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}}],
                    tool_call_id="call1"),
        ChatMessage("system", "notice"),
    ])
    config.chat_backend.prompt_caching = False
    request.allow_tools = False
    asyncio.run(provider.complete(request))
    payload = provider.client.messages.stream.call_args.kwargs
    assert "cache_control" not in payload and "cache_control" not in payload["system"][0]
    assert "tools" not in payload
    assert payload["messages"][-2]["content"][-1] == {
        "type": "tool_use", "id": "call1", "name": "lookup", "input": {"id": 1},
    }
    tool_result = payload["messages"][-1]["content"][0]
    assert tool_result["tool_use_id"] == "call1"
    assert tool_result["content"][0]["source"] == {"type": "base64", "media_type": "image/png", "data": "abc"}
