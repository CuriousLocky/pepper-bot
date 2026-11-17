from types import SimpleNamespace

import pytest

from pepperbot.config import Config
from pepperbot.providers.base import ChatMessage, ChatRequest
from pepperbot.providers.openai_chat import OpenAIChatCompletionsProvider, _wire_messages

IMG_A = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}
IMG_B = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,BBBB"}}


def tool_calls(*ids):
    return [{"id": i, "type": "function", "function": {"name": "fetch_user_info", "arguments": "{}"}} for i in ids]


def test_text_only_tool_messages_are_unchanged():
    wire = _wire_messages([
        ChatMessage(role="assistant", content="", tool_calls=tool_calls("c1")),
        ChatMessage(role="tool", content="2", tool_call_id="c1"),
    ])
    assert wire == [
        {"role": "assistant", "content": "", "tool_calls": tool_calls("c1")},
        {"role": "tool", "content": "2", "tool_call_id": "c1"},
    ]


def test_tool_images_move_to_user_message_after_tool_group():
    wire = _wire_messages([
        ChatMessage(role="user", content="who is this?"),
        ChatMessage(role="assistant", content="", tool_calls=tool_calls("c1", "c2")),
        ChatMessage(role="tool", content=[{"type": "text", "text": "{\"id\":1}"}, IMG_A], tool_call_id="c1"),
        ChatMessage(role="tool", content=[{"type": "text", "text": "{\"id\":2}"}, IMG_B], tool_call_id="c2"),
        ChatMessage(role="assistant", content="done"),
    ])
    assert [m["role"] for m in wire] == ["user", "assistant", "tool", "tool", "user", "assistant"]
    for message in wire:
        if message["role"] == "tool":
            assert isinstance(message["content"], str)
    assert wire[2]["content"].startswith("{\"id\":1}")
    assert "1 image" in wire[2]["content"]
    images = wire[4]["content"]
    assert [p for p in images if p["type"] == "image_url"] == [IMG_A, IMG_B]
    assert "c1" in images[0]["text"] and "c2" in images[2]["text"]


def test_trailing_tool_images_are_flushed():
    wire = _wire_messages([
        ChatMessage(role="assistant", content="", tool_calls=tool_calls("c1")),
        ChatMessage(role="tool", content=[{"type": "text", "text": "ok"}, IMG_A], tool_call_id="c1"),
    ])
    assert wire[-1]["role"] == "user"
    assert wire[-1]["content"][1] == IMG_A


def test_user_images_are_untouched():
    content = [{"type": "text", "text": "look"}, IMG_A]
    wire = _wire_messages([ChatMessage(role="user", content=content)])
    assert wire == [{"role": "user", "content": content}]


def test_single_leading_system_message_is_unchanged():
    wire = _wire_messages([
        ChatMessage(role="system", content="persona"),
        ChatMessage(role="user", content="hi"),
    ])
    assert wire == [{"role": "system", "content": "persona"}, {"role": "user", "content": "hi"}]


def test_leading_system_messages_are_merged():
    wire = _wire_messages([
        ChatMessage(role="system", content="persona"),
        ChatMessage(role="system", content="rules"),
        ChatMessage(role="user", content="hi"),
    ])
    assert wire == [{"role": "system", "content": "persona\n\nrules"}, {"role": "user", "content": "hi"}]


def test_later_system_messages_become_user_notices():
    wire = _wire_messages([
        ChatMessage(role="system", content="persona"),
        ChatMessage(role="user", content="hi"),
        ChatMessage(role="assistant", content="hello"),
        ChatMessage(role="system", content="Alice summoned you."),
        ChatMessage(role="user", content="contract"),
    ])
    assert [m["role"] for m in wire] == ["system", "user", "assistant", "user", "user"]
    assert wire[0]["content"] == "persona"
    assert wire[3]["content"] == "[System notice] Alice summoned you."


def test_system_notice_after_tool_images_keeps_order():
    wire = _wire_messages([
        ChatMessage(role="system", content="persona"),
        ChatMessage(role="assistant", content="", tool_calls=tool_calls("c1")),
        ChatMessage(role="tool", content=[{"type": "text", "text": "ok"}, IMG_A], tool_call_id="c1"),
        ChatMessage(role="system", content="note"),
    ])
    assert [m["role"] for m in wire] == ["system", "assistant", "tool", "user", "user"]
    assert wire[3]["content"][1] == IMG_A
    assert wire[4]["content"] == "[System notice] note"


@pytest.mark.asyncio
async def test_complete_sends_standard_tool_messages():
    config = Config(
        bot={"token": "t", "name": "Pepper"},
        api={"url": "http://example.com/v1", "key": "k", "model": "m"},
    )
    provider = OpenAIChatCompletionsProvider(config)
    captured = {}

    async def create(**kwargs):
        captured.update(kwargs)
        message = SimpleNamespace(content="hi", tool_calls=None, model_dump=lambda **_: {"content": "hi"})
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

    provider.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    await provider.complete(ChatRequest(model="m", messages=[
        ChatMessage(role="assistant", content="", tool_calls=tool_calls("c1")),
        ChatMessage(role="tool", content=[{"type": "text", "text": "ok"}, IMG_A], tool_call_id="c1"),
    ]))
    roles = [m["role"] for m in captured["messages"]]
    assert roles == ["assistant", "tool", "user"]
    assert isinstance(captured["messages"][1]["content"], str)
