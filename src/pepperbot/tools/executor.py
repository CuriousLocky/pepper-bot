import json
import logging
import os
from dataclasses import dataclass, field
from random import randint
from typing import Any, Awaitable, Callable, Dict, List, Optional

from get_url_content import get_url_content
from image_gen import generate_image, image_edit
from pepperbot.tools.image_references import resolve_references
from websearch import web_search

from pepperbot.config import Config
from pepperbot.history.attachments import AttachmentStore
from pepperbot.history.models import AttachmentRef, Thread
from pepperbot.providers.base import ChatMessage, Content, ToolCall
from pepperbot.telegram.user_info import TelegramUserInfo

logger = logging.getLogger(__name__)


@dataclass
class ToolRuntime:
    chat_id: int
    thread: Thread
    attachment_store: AttachmentStore
    schedule_func: Optional[Callable[[int, str, str], Awaitable[str]]] = None
    list_func: Optional[Callable[[], Awaitable[str]]] = None
    block_user_func: Optional[Callable[[int, int], Awaitable[str]]] = None
    generated_images: List[str] = field(default_factory=list)
    generated_image_context: Dict[str, str] = field(default_factory=dict)
    bot: Any = None
    tool_attachments: Dict[str, List[AttachmentRef]] = field(default_factory=dict)


class ToolExecutor:
    def __init__(self, config: Config, memory_manager: Any, user_info: Optional[TelegramUserInfo] = None):
        self.config = config
        self.memory_manager = memory_manager
        self.user_info = user_info or TelegramUserInfo(config, memory_manager)

    async def execute(self, tool_calls: List[ToolCall], runtime: ToolRuntime) -> List[ChatMessage]:
        results: List[ChatMessage] = []
        for tool_call in tool_calls:
            try:
                output = await self._execute_one(tool_call, runtime)
            except Exception as exc:
                logger.exception("Tool execution failed: %s", tool_call.name)
                output = f"Error executing tool {tool_call.name}: {exc}"
            results.append(
                ChatMessage(
                    role="tool",
                    content=output,
                    tool_call_id=tool_call.id,
                )
            )
        return results

    async def _execute_one(self, tool_call: ToolCall, runtime: ToolRuntime) -> Content:
        name = tool_call.name
        args = tool_call.arguments
        if name == "fetch_user_info":
            if runtime.bot is None:
                return "Error: Telegram context not available."
            user_id = args.get("user_id")
            if type(user_id) is not int or user_id <= 0:
                return "Error: user_id must be a positive Telegram user ID."
            profile = await self.user_info.fetch(
                runtime.bot, runtime.chat_id, user_id, vision=self.config.chat_supports_vision()
            )
            runtime.tool_attachments[tool_call.id] = [
                runtime.attachment_store.save_data_uri(image, source="telegram", expires_at=runtime.thread.expires_at)
                for image in profile.images
            ]
            return profile.content()
        if name in {"image_generation", "image_edit"}:
            return await self._image_tool(name, args, tool_call.id, runtime)
        if name == "add_short_term_memory":
            await self.memory_manager.add_short_term_event(str(args.get("content", "")))
            return "Short-term memory added successfully."
        if name == "update_user_info":
            telegram_username = args.get("telegram_username")
            if telegram_username is not None:
                telegram_username = str(telegram_username).strip()
                if not telegram_username.startswith("@"):
                    return "Error: telegram_username must start with @."
            await self.memory_manager.update_user_info(
                int(args.get("user_id", 0)),
                str(args.get("name", "")),
                str(args.get("description", "")),
                telegram_username=telegram_username,
            )
            return "User info updated successfully."
        if name == "web_search":
            return json.dumps(web_search(str(args.get("query", "")), self.config.search), ensure_ascii=False)
        if name == "get_url_content":
            return get_url_content(str(args.get("url", "")))
        if name == "set_scheduled_task":
            if not runtime.schedule_func:
                return "Error: Scheduling context not available."
            delay_value = args.get("time_in_minute", args.get("delay_minutes", args.get("minutes")))
            if delay_value is None:
                return "Error: Missing required delay parameter 'time_in_minute'."
            try:
                delay_minutes = int(delay_value)
            except (TypeError, ValueError):
                return "Error: time_in_minute must be an integer number of minutes."
            return await runtime.schedule_func(
                delay_minutes,
                str(args.get("title", "Untitled")),
                str(args.get("content", "")),
            )
        if name == "get_scheduled_task_list":
            if not runtime.list_func:
                return "Error: Scheduling context not available."
            return await runtime.list_func()
        if name == "block_user":
            if not runtime.block_user_func:
                return "Error: Blacklist context not available."
            return await runtime.block_user_func(
                int(args.get("user_id", 0)), int(args.get("duration_minutes", 0))
            )
        if name == "randint":
            return str(randint(int(args.get("a", 0)), int(args.get("b", 0))))
        if name == "fetch_skill":
            return await self._fetch_skill(str(args.get("skill_name", "")))
        return f"Unknown tool: {name}"

    async def _image_tool(self, name: str, args: Dict[str, Any], tool_call_id: str, runtime: ToolRuntime) -> str:
        prompt = args.get("description")
        if not isinstance(prompt, str) or not prompt.strip():
            return "Error: description must be non-empty text."
        if name == "image_edit":
            if not self.config.image_edit.enabled:
                return "Image editing is disabled."
            def message_images(mid):
                target = runtime.thread.get_message(mid)
                return [a for a in target.attachments if a.kind == "image"] if target else None

            refs = resolve_references(args, self.config.image_edit.max_reference_images,
                                      message_images, runtime.attachment_store.read_data_uri)
            result = await image_edit(prompt, self.config, refs)
        else:
            if set(args) - {"description"}:
                return "Error: image_generation accepts only text; use image_edit for reference images."
            result = await generate_image(prompt, self.config)
        success, full_res_base64, resized_base64, text_content = result
        if not success or not full_res_base64:
            return f"Failed to generate image. Model output:\n{text_content}"
        runtime.generated_images.append(full_res_base64)
        if resized_base64:
            runtime.generated_image_context[tool_call_id] = resized_base64
        output = "The image is successfully generated and will attach to the next message."
        if text_content:
            output += f"\n\n{text_content}"
        return output

    async def _fetch_skill(self, skill_name: str) -> str:
        if not self.config.skills.enabled:
            return "Skills feature is disabled."
        skill_path = os.path.join(self.config.skills.root_path, f"{skill_name}.md")
        if not os.path.isfile(skill_path):
            return f"Skill '{skill_name}' not found."
        with open(skill_path, "r", encoding="utf-8") as f:
            return f.read()
