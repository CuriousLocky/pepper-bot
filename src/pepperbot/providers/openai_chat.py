import json
import logging
from typing import Any, Dict, List, Tuple

from openai import AsyncOpenAI

from pepperbot.config import Config
from pepperbot.providers.base import ChatMessage, ChatProvider, ChatRequest, ChatResult, ToolCall

logger = logging.getLogger(__name__)


def _message_to_dict(message: ChatMessage) -> Dict[str, Any]:
    data: Dict[str, Any] = {"role": message.role, "content": message.content}
    if message.name:
        data["name"] = message.name
    if message.tool_calls:
        data["tool_calls"] = message.tool_calls
    if message.tool_call_id:
        data["tool_call_id"] = message.tool_call_id
    return data


def _split_tool_content(content: Any) -> Tuple[str, List[Dict[str, Any]]]:
    """Split tool content into its text and any non-text (image) parts."""
    if not isinstance(content, list):
        return _content_to_text(content), []
    media = [part for part in content if not (isinstance(part, dict) and part.get("type") == "text")]
    return _content_to_text(content), media


def _wire_messages(messages: List[ChatMessage]) -> List[Dict[str, Any]]:
    """Convert messages to the standard Chat Completions wire format.

    The Chat Completions spec only allows text in ``tool`` messages, and some
    backends (e.g. Vertex Gemini behind an OpenAI-compatible proxy) reject image
    parts there. Tool messages are therefore sent as text, and images returned
    by a group of tool results are sent in one ``user`` message placed directly
    after that group, so tool results still directly follow their tool calls.

    Some backends (again Vertex Gemini behind the proxy) keep only the last
    ``system`` message as the system instruction, silently dropping the persona
    when a system notice appears later in the conversation. Leading system
    messages are therefore merged into one, and later system messages are sent
    as ``user`` messages marked as system notices.
    """
    wire: List[Dict[str, Any]] = []
    pending_media: List[Dict[str, Any]] = []

    def flush() -> None:
        if pending_media:
            wire.append({"role": "user", "content": list(pending_media)})
            pending_media.clear()

    leading_system: List[str] = []
    index = 0
    while index < len(messages) and messages[index].role == "system":
        leading_system.append(_content_to_text(messages[index].content))
        index += 1
    if leading_system:
        wire.append({"role": "system", "content": "\n\n".join(text for text in leading_system if text)})

    for message in messages[index:]:
        if message.role == "system":
            flush()
            wire.append({"role": "user", "content": f"[System notice] {_content_to_text(message.content)}"})
            continue
        if message.role != "tool":
            flush()
            wire.append(_message_to_dict(message))
            continue
        text, media = _split_tool_content(message.content)
        if media:
            noun = "image" if len(media) == 1 else "images"
            text = (
                f"{text}\n[{len(media)} {noun} returned by this tool call "
                "will be shown in the next message]"
            ).strip()
            pending_media.append({
                "type": "text",
                "text": (
                    f"[Tool output, not a user message] {noun.capitalize()} returned by "
                    f"tool call {message.tool_call_id}:"
                ),
            })
            pending_media.extend(media)
        data = _message_to_dict(message)
        data["content"] = text
        wire.append(data)
    flush()
    return wire


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "".join(parts)
    return str(content)


class OpenAIChatCompletionsProvider(ChatProvider):
    def __init__(self, config: Config, api_key: str | None = None, base_url: str | None = None):
        self.config = config
        self.client = AsyncOpenAI(api_key=api_key or config.chat_api_key() or None,
                                  base_url=base_url or config.chat_api_url() or None)

    async def complete(self, request: ChatRequest) -> ChatResult:
        kwargs: Dict[str, Any] = {
            "model": request.model,
            "messages": _wire_messages(request.messages),
            "temperature": request.temperature,
        }
        if request.max_tokens is not None:
            kwargs["max_tokens"] = request.max_tokens
        if request.allow_tools and self.config.chat_backend.supports_tools and request.tools:
            kwargs["tools"] = request.tools
            kwargs["tool_choice"] = "auto"
        if (
            request.reasoning_effort
            and self.config.chat_backend.supports_reasoning_effort
        ):
            kwargs["reasoning_effort"] = request.reasoning_effort

        response = await self.client.chat.completions.create(**kwargs)
        if not response.choices:
            raise RuntimeError("Backend returned no choices for chat completion")
        choice = response.choices[0]
        message = choice.message
        assistant_message = message.model_dump(exclude_none=True)
        parsed_tool_calls: List[ToolCall] = []

        for tool_call in getattr(message, "tool_calls", None) or []:
            raw_arguments = tool_call.function.arguments or "{}"
            try:
                arguments = json.loads(raw_arguments)
                if not isinstance(arguments, dict):
                    arguments = {"value": arguments}
            except Exception:
                logger.warning("Tool call %s has invalid JSON arguments", tool_call.id)
                arguments = {}
            parsed_tool_calls.append(
                ToolCall(
                    id=tool_call.id,
                    name=tool_call.function.name,
                    arguments=arguments,
                    raw_arguments=raw_arguments,
                )
            )

        return ChatResult(
            text=_content_to_text(getattr(message, "content", None)),
            tool_calls=parsed_tool_calls,
            finish_reason=getattr(choice, "finish_reason", "") or "",
            assistant_message=assistant_message,
            raw=response,
        )
