from pepperbot.config import ChatBackendConfig, Config
from pepperbot.providers.base import ChatProvider, EmbeddingProvider
from pepperbot.providers.openai_chat import OpenAIChatCompletionsProvider
from pepperbot.providers.openai_embeddings import OpenAIEmbeddingsProvider


def create_chat_provider(config: Config) -> ChatProvider:
    if config.chat_provider_name() == "anthropic":
        from pepperbot.providers.anthropic_chat import AnthropicChatProvider

        return AnthropicChatProvider(config)
    if config.chat_provider_name() == "openai_responses":
        raise NotImplementedError("OpenAI Responses provider is planned but not implemented in this version.")
    return OpenAIChatCompletionsProvider(config)


def create_tool_provider(config: Config) -> ChatProvider:
    tool = config.tool_model
    provider = tool.provider or config.api.provider
    same_chat = provider == config.chat_provider_name()
    backend = ChatBackendConfig(
        provider=provider,
        api_url=tool.api_url or (config.chat_api_url() if same_chat else ""),
        api_key=tool.api_key or (config.chat_api_key() if same_chat else ""),
        model=config.tool_model_name(),
        prompt_caching=tool.prompt_caching,
        stream=tool.stream,
    )
    return create_chat_provider(config.model_copy(update={"chat_backend": backend}))


def create_embedding_provider(config: Config) -> EmbeddingProvider:
    return OpenAIEmbeddingsProvider(api_key=config.embedding_api_key(), base_url=config.embedding_api_url())
