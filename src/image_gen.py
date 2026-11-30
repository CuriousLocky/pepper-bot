import asyncio
import base64
import logging
from io import BytesIO
from typing import Any

import requests
from openai import APIStatusError, AsyncOpenAI
from PIL import Image

from pepperbot.config import Config

logger = logging.getLogger(__name__)


def _get(value: Any, key: str, default=None):
    if isinstance(value, dict):
        return value.get(key, default)
    result = getattr(value, key, None)
    if result is None:
        result = (getattr(value, "model_extra", None) or {}).get(key, default)
    return result


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(_get(part, "text", "")) for part in content if _get(part, "type") == "text")
    return ""


def _image_source(item: Any) -> bytes | str:
    encoded = _get(item, "b64_json")
    if encoded:
        return base64.b64decode(encoded, validate=True)
    url = _get(item, "url")
    if not url:
        image_url = _get(item, "image_url")
        url = image_url if isinstance(image_url, str) else _get(image_url, "url")
    if not isinstance(url, str) or not url:
        raise ValueError("Image response contains neither a URL nor b64_json")
    return url


def _prepare_image(source: bytes | str, scale: float, timeout: float) -> tuple[str, str]:
    if isinstance(source, bytes):
        raw = source
    elif source.startswith("data:"):
        header, separator, encoded = source.partition(",")
        if not separator or ";base64" not in header:
            raise ValueError("Image response contains an invalid base64 data URI")
        raw = base64.b64decode(encoded, validate=True)
    else:
        # Signed provider URLs are downloaded without sending the API credential.
        with requests.get(source, timeout=timeout) as response:
            response.raise_for_status()
            raw = response.content

    with Image.open(BytesIO(raw)) as image:
        image.load()
        mime_type = Image.MIME.get(image.format, "image/png")
        full_res = f"data:{mime_type};base64," + base64.b64encode(raw).decode("ascii")
        size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
        resized = image.resize(size, Image.Resampling.LANCZOS)
        if resized.mode not in {"1", "L", "LA", "P", "RGB", "RGBA", "I", "I;16"}:
            resized = resized.convert("RGB")
        output = BytesIO()
        resized.save(output, format="PNG")
    preview = "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")
    return full_res, preview


async def generate_image(
    prompt: str, config: Config,
) -> tuple[bool, str | None, str | None, str]:
    """Return (success, full-resolution data URI, history-preview data URI, text)."""
    return await _request_image(prompt, config, edit=False)


async def image_edit(prompt: str, config: Config, references: list[str]):
    return await _request_image(prompt, config, edit=True, references=references)


def _upload(reference: str, pos: int):
    header, _, encoded = reference.partition(",")
    if not header.startswith("data:image/") or not header.endswith(";base64"):
        raise ValueError(f"Reference {pos}: expected a base64 image attachment.")
    try:
        raw = base64.b64decode(encoded, validate=True)
        with Image.open(BytesIO(raw)) as source:
            fmt = source.format
            return (f"reference-{pos}.{fmt.lower()}", raw, Image.MIME[fmt])
    except (ValueError, OSError, KeyError) as exc:
        raise ValueError(f"Reference {pos}: unreadable image; ask for it to be resent.") from exc


async def _request_image(prompt: str, config: Config, *, edit: bool, references: list[str] | None = None):
    settings = config.image_edit if edit else config.image_generation
    if not settings.enabled:
        return False, None, None, "Image editing is disabled." if edit else "Image generation is disabled."

    try:
        async with AsyncOpenAI(
            api_key=settings.api_key or config.api.openai_key or None,
            base_url=settings.api_url or config.api.openai_url or None,
            timeout=settings.timeout_seconds,
        ) as client:
            params = dict(settings.request_params)
            if edit or settings.api_format == "images_generations":
                if edit:
                    if not isinstance(references, list) or not 1 <= len(references) <= settings.max_reference_images:
                        raise ValueError(f"Expected 1–{settings.max_reference_images} reference images.")
                    files = [_upload(ref, i) for i, ref in enumerate(references, 1)]
                    try:
                        response = await client.images.edit(model=settings.model, prompt=prompt,
                                                            image=files[0] if len(files) == 1 else files,
                                                            extra_body=params)
                    except APIStatusError as exc:
                        if len(files) > 1 and exc.status_code in {400, 413, 415, 422, 501}:
                            detail = exc.body.get("message") if isinstance(exc.body, dict) else None
                            return False, None, None, (
                                f"The edit endpoint rejected this {len(files)}-reference request (HTTP {exc.status_code}). "
                                f"Provider: {str(detail or 'No detail available')[:400]}. "
                                "Check image format, size and endpoint reference limits. If only single-image edits "
                                "are supported, ask which reference to use; do not silently drop images."
                            )
                        raise
                else:
                    response = await client.images.generate(model=settings.model, prompt=prompt, extra_body=params)
                # SiliconFlow returns images[], often also data[]. OpenAI-compatible
                # providers may return data[].b64_json instead of a URL.
                images = _get(response, "data") or _get(response, "images")
                if not images:
                    raise ValueError("Images API returned no images in data or images")
                source = _image_source(images[0])
                text = _text(_get(images[0], "revised_prompt"))
            else:
                params.setdefault("temperature", 1.0)
                response = await client.chat.completions.create(
                    model=settings.model, messages=[{"role": "user", "content": prompt}], extra_body=params,
                )
                choices = _get(response, "choices")
                if not choices:
                    raise ValueError("Chat image backend returned no choices")
                message = _get(choices[0], "message")
                text = _text(_get(message, "content"))
                images = _get(message, "images")
                if not images:
                    return False, None, None, text or "Image URL not found in chat response."
                source = _image_source(images[0])

        full_res, preview = await asyncio.to_thread(
            _prepare_image, source, settings.resolution_scale, settings.timeout_seconds,
        )
        return True, full_res, preview, text
    except Exception as exc:
        logger.exception("Image request failed (%s)", "images_edits" if edit else settings.api_format)
        return False, None, None, str(exc)
