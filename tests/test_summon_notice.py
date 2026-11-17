from datetime import datetime
from types import SimpleNamespace

from pepperbot.config import Config
from pepperbot.conversation.models import IncomingMessage
from pepperbot.conversation.service import ConversationService
from memory import UserInfoEntry


def make_service():
    service = object.__new__(ConversationService)
    service.config = Config(
        bot={"token": "t", "name": "Pepper", "command": "pepper"},
        api={"url": "http://example.com/v1", "key": "k", "model": "m"},
    )
    service.memory_manager = SimpleNamespace(
        user_info={123: UserInfoEntry(user_id=123, name="AliceAlias", description="Known")}
    )
    return service


def make_thread(service):
    thread = SimpleNamespace(messages=[])
    thread.next_message_id = lambda: f"m{len(thread.messages)}"
    service.history = SimpleNamespace(add_message=lambda t, m: t.messages.append(m))
    return thread


def incoming(text="", attachments=None, is_command=True):
    return IncomingMessage(
        chat_id=1,
        telegram_message_id=10,
        user_id=123,
        user_name="TelegramAlice",
        text=text,
        created_at=datetime.now(),
        is_command=is_command,
        is_reply_to_bot=not is_command,
        attachments=attachments or [],
    )


def test_bare_command_becomes_system_summon_notice():
    service = make_service()
    thread = make_thread(service)

    message = service._append_user_message(thread, incoming(), reply_to_id=None)

    assert message.role == "system"
    assert message.author.name == "System"
    assert "AliceAlias (user_id 123)" in message.content
    assert "/pepper" in message.content
    assert "Hello" not in message.content
    assert message.metadata["kind"] == "summon"
    assert message.metadata["summoned_by"] == 123
    assert message.telegram_refs[0].message_id == 10


def test_bare_command_reply_points_to_referenced_message():
    service = make_service()
    thread = make_thread(service)

    message = service._append_user_message(thread, incoming(), reply_to_id="m0")

    assert message.reply_to == "m0"
    assert "reply to message m0" in message.content


def test_command_with_text_stays_user_message():
    service = make_service()
    thread = make_thread(service)

    message = service._append_user_message(thread, incoming(text="你好"), reply_to_id=None)

    assert message.role == "user"
    assert message.content == "你好"
    assert message.author.name == "AliceAlias"
