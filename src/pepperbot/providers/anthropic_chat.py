import json

from anthropic import AsyncAnthropic

from pepperbot.config import Config
from pepperbot.providers.base import ChatMessage, ChatProvider, ChatRequest, ChatResult, Content, ToolCall


def _blocks(content: Content) -> list[dict]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content.strip() else []
    blocks = []
    for part in content:
        if part["type"] == "text":
            if part["text"].strip():
                blocks.append({"type": "text", "text": part["text"]})
        elif part["type"] == "image_url":
            url = part["image_url"]["url"]
            if url.startswith("data:"):
                media_type, data = url[5:].split(";base64,", 1)
                source = {"type": "base64", "media_type": media_type, "data": data}
            else:
                source = {"type": "url", "url": url}
            blocks.append({"type": "image", "source": source})
        else:
            raise ValueError(f"Unsupported Anthropic content type: {part['type']}")
    return blocks


def _messages(history: list[ChatMessage]) -> tuple[list, list]:
    system = []
    messages = []
    for message in history:
        role = message.role
        blocks = _blocks(message.content)
        if role == "system":
            if not messages:
                system.extend(blocks)
                continue
            role = "user"
            blocks.insert(0, {"type": "text", "text": "[System notice]"})
        elif role == "tool":
            role = "user"
            blocks = [{"type": "tool_result", "tool_use_id": message.tool_call_id, "content": blocks}]
        elif role == "assistant":
            for call in message.tool_calls or []:
                function = call["function"]
                blocks.append({
                    "type": "tool_use", "id": call["id"], "name": function["name"],
                    "input": json.loads(function["arguments"] or "{}"),
                })
        if blocks:
            if messages and messages[-1]["role"] == role:
                messages[-1]["content"].extend(blocks)
            else:
                messages.append({"role": role, "content": blocks})
    return system, messages


class AnthropicChatProvider(ChatProvider):
    def __init__(self, config: Config):
        self.config = config
        self.client = AsyncAnthropic(api_key=config.chat_api_key() or None, base_url=config.chat_api_url() or None)

    async def complete(self, request: ChatRequest) -> ChatResult:
        system, messages = _messages(request.messages)
        params = {
            "model": request.model,
            "messages": messages,
            "max_tokens": request.max_tokens or self.config.context.max_ai_response_token,
        }
        if system:
            params["system"] = system
        if self.config.chat_backend.prompt_caching:
            params["cache_control"] = {"type": "ephemeral"}
            if system:
                system[-1]["cache_control"] = {"type": "ephemeral"}
        if request.allow_tools and self.config.chat_backend.supports_tools and request.tools:
            params["tools"] = [
                {"name": fn["name"], "description": fn.get("description", ""), "input_schema": fn["parameters"]}
                for fn in (tool["function"] for tool in request.tools)
            ]

        use_stream = self.config.chat_backend.stream
        if use_stream is None:
            use_stream = self.config.api.stream
        if use_stream:
            async with self.client.messages.stream(**params) as stream:
                response = await stream.get_final_message()
        else:
            response = await self.client.messages.create(**params)
        text = "".join(block.text for block in response.content if block.type == "text")
        calls = [
            ToolCall(block.id, block.name, block.input, json.dumps(block.input, ensure_ascii=False))
            for block in response.content if block.type == "tool_use"
        ]
        assistant = {"role": "assistant", "content": text}
        if calls:
            assistant["tool_calls"] = [
                {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": call.raw_arguments}}
                for call in calls
            ]
        return ChatResult(text=text, tool_calls=calls, finish_reason=response.stop_reason or "",
                          assistant_message=assistant, raw=response)
