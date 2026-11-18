import base64
import json
from io import BytesIO

import httpx
import pytest
import requests
from openai import AsyncOpenAI as SDKClient
from PIL import Image
from pydantic import ValidationError

import image_gen
from config import Config as LegacyConfig
from pepperbot.config import Config, ImageEditConfig, ImageGenerationConfig
from pepperbot.tools.registry import ToolRegistry
from pepperbot.tools.image_references import resolve_references


def image_bytes(format="PNG", size=(8, 6)):
    output = BytesIO()
    Image.new("RGB", size, "red").save(output, format=format)
    return output.getvalue()


def data_uri(raw):
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def dimensions(uri):
    with Image.open(BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as image:
        return image.size


def make_config(config_class=Config, **image_settings):
    return config_class(
        bot={"token": "test-token"},
        api={"url": "https://default.example/v1", "key": "default-key", "model": "chat-model"},
        model_params={}, context={},
        image_generation={"enabled": True, "model": "Tongyi-MAI/Z-Image", **image_settings},
    )


def mock_api(monkeypatch, response, status=200):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(status, json=response)

    def client(**kwargs):
        return SDKClient(
            **kwargs, max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )

    monkeypatch.setattr(image_gen, "AsyncOpenAI", client)
    return calls


def mock_download(monkeypatch, raw, status=200):
    calls = []

    def download(url, **kwargs):
        calls.append((url, kwargs))
        response = requests.Response()
        response.status_code = status
        response.url = url
        response._content = raw
        response._content_consumed = True
        return response

    monkeypatch.setattr(image_gen.requests, "get", download)
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize("config_class", [Config, LegacyConfig])
async def test_images_api_request_options_and_base64_response(monkeypatch, config_class):
    raw = image_bytes()
    calls = mock_api(monkeypatch, {"created": 123, "data": [{"b64_json": base64.b64encode(raw).decode(), "revised_prompt": "A red mug"}]})
    params = {"image_size": "512x512", "seed": 42, "negative_prompt": "text", "num_inference_steps": 20}
    config = make_config(
        config_class, api_format="images_generations", api_url="https://images.example/v1",
        api_key="image-key", request_params=params, timeout_seconds=45,
    )
    success, full, preview, text = await image_gen.generate_image("A mug", config)
    assert success
    assert dimensions(full) == (8, 6)
    assert dimensions(preview) == (4, 3)
    assert text == "A red mug"
    assert str(calls[0].url) == "https://images.example/v1/images/generations"
    assert calls[0].headers["Authorization"] == "Bearer image-key"
    assert calls[0].extensions["timeout"]["read"] == 45
    assert json.loads(calls[0].content) == {"model": "Tongyi-MAI/Z-Image", "prompt": "A mug", **params}
    assert config.image_generation.request_params == params


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["data", "images"])
async def test_provider_url_response_even_when_base64_was_requested(monkeypatch, field):
    raw = image_bytes(format="JPEG")
    url = "https://cdn.example/image.jpg?signature=test"
    calls = mock_api(monkeypatch, {"created": 123, field: [{"url": url}], "seed": 42})
    downloads = mock_download(monkeypatch, raw)
    config = make_config(api_format="images_generations", request_params={"size": "768x512", "response_format": "b64_json"})
    success, full, preview, text = await image_gen.generate_image("A mug", config)
    assert success
    assert full.startswith("data:image/jpeg;base64,")
    assert dimensions(preview) == (4, 3)
    assert text == ""
    assert str(calls[0].url) == "https://default.example/v1/images/generations"
    assert calls[0].headers["Authorization"] == "Bearer default-key"
    assert downloads == [(url, {"timeout": 180})]
    assert json.loads(calls[0].content)["response_format"] == "b64_json"


@pytest.mark.asyncio
@pytest.mark.parametrize("image_field", ["url", "image_url"])
async def test_legacy_gemini_chat_generation(monkeypatch, image_field):
    uri = data_uri(image_bytes())
    source = {image_field: uri if image_field == "url" else {"url": uri}}
    calls = mock_api(monkeypatch, {
        "id": "chat-image", "choices": [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": "Here is your image.", "images": [source],
        }}],
    })
    config = make_config(model="gemini-3-image", request_params={"temperature": 0.8, "modalities": ["text", "image"]})
    success, full, preview, text = await image_gen.generate_image("Make it blue", config)
    assert success
    assert text == "Here is your image."
    assert dimensions(full) == (8, 6)
    assert dimensions(preview) == (4, 3)
    assert calls[0].url.path == "/v1/chat/completions"
    body = json.loads(calls[0].content)
    assert body["temperature"] == 0.8
    assert body["modalities"] == ["text", "image"]
    assert body["messages"][0]["content"] == "Make it blue"


@pytest.mark.asyncio
async def test_chat_default_text_prompt_and_temperature_remain_compatible(monkeypatch):
    calls = mock_api(monkeypatch, {"choices": [{"message": {
        "role": "assistant", "content": "", "images": [{"url": data_uri(image_bytes())}],
    }}]})
    success, *_ = await image_gen.generate_image("A mug", make_config())
    assert success
    body = json.loads(calls[0].content)
    assert body["temperature"] == 1.0
    assert body["messages"] == [{"role": "user", "content": "A mug"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("config_class", [Config, LegacyConfig])
async def test_edit_uses_own_settings_and_uploads_reference_file(monkeypatch, config_class):
    uri = data_uri(image_bytes())
    calls = mock_api(monkeypatch, {"images": [{"url": uri}]})
    config = make_config(config_class, enabled=False)
    config.image_edit = ImageEditConfig(enabled=True, api_url="https://edit.example/v1", api_key="edit-key", request_params={"size": "1024x1024"})
    success, *_ = await image_gen.image_edit("Make it blue", config, [uri])
    assert success
    request, = calls
    assert str(request.url) == "https://edit.example/v1/images/edits"
    assert request.headers["Authorization"] == "Bearer edit-key"
    assert request.headers["Content-Type"].startswith("multipart/form-data")
    assert b'name="image"; filename="reference-1.png"' in request.content
    for field in (image_bytes(), b"1024x1024", b"Make it blue", b"gpt-image-2"):
        assert field in request.content


@pytest.mark.asyncio
async def test_disabled_tools_make_no_request(monkeypatch):
    calls = mock_api(monkeypatch, {})
    config = make_config(enabled=False)
    for result in (await image_gen.generate_image("Draw", config), await image_gen.image_edit("Edit", config, [data_uri(image_bytes())])):
        assert result[:3] == (False, None, None)
        assert "disabled" in result[3]
    assert not calls


@pytest.mark.parametrize("generate", [False, True])
@pytest.mark.parametrize("edit", [False, True])
def test_image_tool_registration(generate, edit):
    config = make_config(enabled=generate)
    config.image_edit.enabled = edit
    tools = {t["function"]["name"]: t["function"]["parameters"] for t in ToolRegistry(config).chat_tools()}
    assert ("image_generation" in tools) == generate
    assert ("image_edit" in tools) == edit
    if generate:
        assert set(tools["image_generation"]["properties"]) == {"description"}
    if edit:
        assert set(tools["image_edit"]["required"]) == {"description", "references"}


@pytest.mark.asyncio
@pytest.mark.parametrize("reject", [False, True])
async def test_multi_edit_uses_configured_limit_and_order(monkeypatch, reject):
    config = make_config()
    config.image_edit = ImageEditConfig(enabled=True, max_reference_images=3)
    refs = [image_bytes(size=(i, 5)) for i in (2, 3, 4)]
    calls = mock_api(monkeypatch, {"error": {"message": "only one image"}} if reject else
                     {"data": [{"url": data_uri(refs[0])}]}, 400 if reject else 200)
    schema = next(t["function"] for t in ToolRegistry(config).chat_tools() if t["function"]["name"] == "image_edit")
    assert schema["parameters"]["properties"]["references"]["maxItems"] == 3
    result = await image_gen.image_edit("Combine", config, list(map(data_uri, refs)))
    assert result[0] == (not reject)
    if reject:
        assert "HTTP 400" in result[3] and "ask which reference" in result[3] and "only one image" in result[3]
    body = calls[0].content
    assert body.count(b'name="image[]"') == 3
    assert body.index(refs[0]) < body.index(refs[1]) < body.index(refs[2])


def test_select_images_in_prompt_order():
    args = {"description": "Combine", "references": [{"msg_id": "m2"}, {"msg_id": "m1", "image_index": 2}]}
    images = {"m1": ["a", "b"], "m2": ["c"]}
    assert resolve_references(args, 2, images.get, str) == ["c", "b"]


@pytest.mark.parametrize("refs,expected", [
    ([], "non-empty array"), ([{"msg_id": 1}], "internal message ID"),
    ([{"msg_id":"m2"}], "not found"), ([{"msg_id":"m3"}], "no images"),
    ([{"msg_id":"m1"}], "specify image_index"), ([{"msg_id":"m1","image_index":0}], "from 1 to 2"),
    ([{"msg_id":"m1","image_index":True}], "from 1 to 2"), ([{"msg_id":"m4"}], "unavailable"),
    ([{"msg_id":"m4"}]*3, "at most 2"),
])
def test_invalid_references_return_actionable_errors(refs, expected):
    with pytest.raises(ValueError, match=expected):
        resolve_references({"description": "Edit", "references": refs}, 2,
                           {"m1": ["a","b"], "m3": [], "m4": [None]}.get, lambda x: x)


@pytest.mark.asyncio
@pytest.mark.parametrize("body,status,error", [
    ({"data": []}, 200, "no images"),
    ({"data": [{}]}, 200, "neither a URL nor b64_json"),
    ({"images": [{"b64_json": "@@@"}]}, 200, "base64"),
    ({"images": [{"url": "data:image/png,not-base64"}]}, 200, "invalid base64 data URI"),
    ({"error": {"message": "upstream image request failed with status 404"}}, 404, "upstream image request failed"),
])
async def test_images_api_errors_are_returned_to_tool(monkeypatch, body, status, error):
    mock_api(monkeypatch, body, status)
    success, full, preview, text = await image_gen.generate_image("A mug", make_config(api_format="images_generations"))
    assert not success
    assert full is None and preview is None
    assert error in text


@pytest.mark.asyncio
async def test_expired_provider_image_url_is_reported(monkeypatch):
    mock_api(monkeypatch, {"data": [{"url": "https://cdn.example/expired.png"}]})
    mock_download(monkeypatch, b"expired", status=403)
    result = await image_gen.generate_image("A mug", make_config(api_format="images_generations"))
    assert result[0] is False
    assert "403" in result[3]


@pytest.mark.asyncio
async def test_tiny_history_scale_never_produces_zero_sized_image(monkeypatch):
    mock_api(monkeypatch, {"images": [{"url": data_uri(image_bytes(size=(1, 1)))}]})
    success, full, preview, _ = await image_gen.generate_image("Pixel", make_config(api_format="images_generations", resolution_scale=0.01))
    assert success
    assert dimensions(full) == dimensions(preview) == (1, 1)


@pytest.mark.parametrize("settings", [
    {"api_format": "unknown"}, {"resolution_scale": 0}, {"timeout_seconds": 0},
    {"request_params": {"model": "other"}}, {"request_params": {"prompt": "fixed"}},
    {"request_params": {"image": "ignored-reference"}}, {"request_params": {"stream": True}},
    {"request_params": {"batch_size": 2}},
])
def test_invalid_image_configuration_is_rejected(settings):
    with pytest.raises(ValidationError):
        ImageGenerationConfig(**settings)
