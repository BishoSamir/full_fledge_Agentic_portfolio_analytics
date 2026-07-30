"""Highly available OpenRouter gateway for every workflow LLM call."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import uuid
from collections.abc import Iterable, Sequence
from typing import Any, TypeVar

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.utils.function_calling import (
    convert_to_openai_function,
    convert_to_openai_tool,
)
from openrouter import OpenRouter
from openrouter.utils import BackoffStrategy, RetryConfig
from pydantic import BaseModel, ValidationError


load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PRIORITY: tuple[str, ...] = (
    "deepseek/deepseek-v4-flash",
    "xiaomi/mimo-v2.5",
    "deepseek/deepseek-v4-pro",
    "tencent/hy3",
)

_MODEL_ID_PATTERN = re.compile(r"^[A-Za-z0-9._~:-]+/[A-Za-z0-9._~:-]+$")
_MODEL_LABELS = {
    "deepseek/deepseek-v4-flash": "DeepSeek V4 Flash",
    "xiaomi/mimo-v2.5": "Xiaomi MiMo V2.5",
    "deepseek/deepseek-v4-pro": "DeepSeek V4 Pro",
    "tencent/hy3": "Tencent HY3",
}
_STRUCTURED_MODEL = TypeVar("_STRUCTURED_MODEL", bound=BaseModel)


class LLMGatewayError(RuntimeError):
    """Base error for gateway configuration and availability failures."""


class LLMGatewayConfigurationError(LLMGatewayError):
    """Raised when the OpenRouter gateway configuration is invalid."""


class LLMGatewayInvalidModelError(LLMGatewayError):
    """Raised when a caller selects a model outside the configured allowlist."""


class LLMGatewayUnavailableError(LLMGatewayError):
    """Raised after OpenRouter and every configured model fallback are exhausted."""


class _UnusableResponseError(ValueError):
    """Internal signal that a successful response cannot be consumed safely."""


def load_model_priority(raw_value: str | None = None) -> tuple[str, ...]:
    """Load and validate the configured ordered OpenRouter model allowlist."""
    if raw_value is None:
        raw_value = os.getenv("OPENROUTER_MODEL_PRIORITY")
        if raw_value is None:
            return DEFAULT_MODEL_PRIORITY

    models: list[str] = []
    for raw_model in raw_value.split(","):
        model = raw_model.strip()
        if not model or model in models:
            continue
        if not _MODEL_ID_PATTERN.fullmatch(model):
            raise LLMGatewayConfigurationError(
                f"Invalid OpenRouter model ID in OPENROUTER_MODEL_PRIORITY: {model!r}"
            )
        models.append(model)

    if not models:
        raise LLMGatewayConfigurationError(
            "OPENROUTER_MODEL_PRIORITY must contain at least one provider/model ID."
        )
    return tuple(models)


MODEL_PRIORITY = load_model_priority()


def model_label(model_id: str) -> str:
    """Return a readable label without requiring a live catalog request."""
    if model_id in _MODEL_LABELS:
        return _MODEL_LABELS[model_id]
    provider, name = model_id.split("/", 1)
    readable_provider = provider.replace("-", " ").replace("_", " ").title()
    readable_name = name.replace("-", " ").replace("_", " ").title()
    return f"{readable_provider} {readable_name}"


def configured_model_catalog() -> dict[str, Any]:
    """Return the public model-selector catalog from the gateway configuration."""
    return {
        "default_model_id": MODEL_PRIORITY[0],
        "models": [
            {
                "id": model_id,
                "label": model_label(model_id),
                "priority": index,
            }
            for index, model_id in enumerate(MODEL_PRIORITY, start=1)
        ],
    }


def validate_model_id(
    model_id: str | None,
    *,
    model_priority: Sequence[str] = MODEL_PRIORITY,
) -> str:
    """Resolve a preferred model or reject values outside the allowlist."""
    resolved = model_id or model_priority[0]
    if resolved not in model_priority:
        raise LLMGatewayInvalidModelError(
            f"Model {resolved!r} is not in the configured OpenRouter allowlist."
        )
    return resolved


def prioritized_models(
    preferred_model: str | None = None,
    *,
    model_priority: Sequence[str] = MODEL_PRIORITY,
) -> list[str]:
    """Put the selected model first, then preserve configured fallback priority."""
    preferred = validate_model_id(
        preferred_model,
        model_priority=model_priority,
    )
    return [preferred, *(model for model in model_priority if model != preferred)]


_client_lock = threading.Lock()
_shared_client: OpenRouter | None = None


def _bounded_retry_config() -> RetryConfig:
    # The generated SDK retries until max_elapsed_time. Making the first delay
    # longer than that budget yields exactly one retry (two total attempts).
    return RetryConfig(
        strategy="backoff",
        backoff=BackoffStrategy(
            initial_interval=300,
            max_interval=300,
            exponent=1.0,
            max_elapsed_time=250,
            jitter_ms=0,
        ),
        retry_connection_errors=True,
        status_codes_override=["408", "429", "5XX"],
    )


def _create_client() -> OpenRouter:
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise LLMGatewayConfigurationError(
            "OPENROUTER_API_KEY is required before making LLM requests."
        )
    return OpenRouter(
        api_key=api_key,
        http_referer=os.getenv("OPENROUTER_HTTP_REFERER") or None,
        x_open_router_title=(
            os.getenv("OPENROUTER_APP_TITLE")
            or os.getenv("OPENROUTER_X_OPEN_ROUTER_TITLE")
            or None
        ),
        retry_config=_bounded_retry_config(),
        timeout_ms=180_000,
    )


def get_shared_client() -> OpenRouter:
    """Create one reusable SDK client per process."""
    global _shared_client
    if _shared_client is None:
        with _client_lock:
            if _shared_client is None:
                _shared_client = _create_client()
    return _shared_client


def close_shared_client() -> None:
    """Close the shared SDK transports during application shutdown."""
    global _shared_client
    with _client_lock:
        client = _shared_client
        _shared_client = None
    if client is not None:
        client.__exit__(None, None, None)


def _dump_value(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", by_alias=True, exclude_none=True)
    if isinstance(value, dict):
        return {str(key): _dump_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_dump_value(item) for item in value]
    return value


def _message_name(message: BaseMessage) -> str | None:
    return getattr(message, "name", None)


def _serialize_message_content(content: Any) -> Any:
    if isinstance(content, (str, list)):
        return content
    if content is None:
        return ""
    return str(content)


def _serialize_message(message: BaseMessage) -> dict[str, Any]:
    content = _serialize_message_content(message.content)
    name = _message_name(message)

    if isinstance(message, SystemMessage):
        payload: dict[str, Any] = {"role": "system", "content": content}
    elif isinstance(message, HumanMessage):
        payload = {"role": "user", "content": content}
    elif isinstance(message, ToolMessage):
        payload = {
            "role": "tool",
            "content": content,
            "tool_call_id": message.tool_call_id,
        }
    elif isinstance(message, AIMessage):
        payload = {
            "role": "assistant",
            "content": content if content not in ("", []) else None,
        }
        if message.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {
                        "name": call["name"],
                        "arguments": json.dumps(
                            call["args"],
                            ensure_ascii=False,
                            default=str,
                        ),
                    },
                }
                for call in message.tool_calls
            ]
        reasoning = (
            message.additional_kwargs.get("reasoning")
            or message.additional_kwargs.get("reasoning_content")
        )
        if reasoning:
            payload["reasoning"] = reasoning
        reasoning_details = message.additional_kwargs.get("reasoning_details")
        if reasoning_details:
            payload["reasoning_details"] = _dump_value(reasoning_details)
    else:
        raise TypeError(
            f"Unsupported LangChain message type: {type(message).__name__}"
        )

    if name and not isinstance(message, ToolMessage):
        payload["name"] = name
    return payload


def serialize_messages(messages: Iterable[BaseMessage]) -> list[dict[str, Any]]:
    """Convert LangChain messages to OpenRouter chat-completion messages."""
    return [_serialize_message(message) for message in messages]


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)

    parts: list[str] = []
    for item in content:
        dumped = _dump_value(item)
        if isinstance(dumped, str):
            parts.append(dumped)
        elif isinstance(dumped, dict):
            text = dumped.get("text") or dumped.get("content")
            if text:
                parts.append(str(text))
    return "\n".join(parts)


def _response_parts(response: Any) -> tuple[Any, Any, str]:
    choices = getattr(response, "choices", None)
    if not choices:
        raise _UnusableResponseError("OpenRouter returned no completion choices.")
    choice = choices[0]
    message = getattr(choice, "message", None)
    if message is None:
        raise _UnusableResponseError("OpenRouter returned no assistant message.")
    resolved_model = str(getattr(response, "model", "") or "")
    return choice, message, resolved_model


def _parsed_tool_calls(message: Any) -> list[dict[str, Any]]:
    parsed: list[dict[str, Any]] = []
    for raw_call in getattr(message, "tool_calls", None) or []:
        function = getattr(raw_call, "function", None)
        call_id = str(getattr(raw_call, "id", "") or "")
        name = str(getattr(function, "name", "") or "")
        arguments = getattr(function, "arguments", "")
        if not call_id or not name:
            raise _UnusableResponseError(
                "OpenRouter returned an incomplete tool call."
            )
        try:
            parsed_arguments = json.loads(arguments or "{}")
        except (TypeError, json.JSONDecodeError) as exc:
            raise _UnusableResponseError(
                "OpenRouter returned malformed tool arguments."
            ) from exc
        if not isinstance(parsed_arguments, dict):
            raise _UnusableResponseError(
                "OpenRouter tool arguments must be a JSON object."
            )
        parsed.append(
            {
                "id": call_id,
                "name": name,
                "args": parsed_arguments,
            }
        )
    return parsed


def response_to_ai_message(response: Any) -> AIMessage:
    """Convert a non-streaming OpenRouter response to a LangChain AI message."""
    choice, message, resolved_model = _response_parts(response)
    content = _content_text(getattr(message, "content", None)).strip()
    refusal = _content_text(getattr(message, "refusal", None)).strip()
    tool_calls = _parsed_tool_calls(message)
    if not content and refusal:
        content = refusal
    if not content and not tool_calls:
        raise _UnusableResponseError(
            "OpenRouter returned neither content nor tool calls."
        )

    additional_kwargs: dict[str, Any] = {}
    reasoning = getattr(message, "reasoning", None)
    if reasoning:
        additional_kwargs["reasoning_content"] = str(reasoning)
    reasoning_details = getattr(message, "reasoning_details", None)
    if reasoning_details:
        additional_kwargs["reasoning_details"] = _dump_value(reasoning_details)
    if refusal:
        additional_kwargs["refusal"] = refusal

    usage = _dump_value(getattr(response, "usage", None))
    response_metadata = {
        "model": resolved_model,
        "response_id": str(getattr(response, "id", "") or ""),
        "finish_reason": _dump_value(getattr(choice, "finish_reason", None)),
    }
    if usage:
        response_metadata["usage"] = usage

    return AIMessage(
        content=content,
        tool_calls=tool_calls,
        additional_kwargs=additional_kwargs,
        response_metadata=response_metadata,
    )


def _matching_model_index(models: Sequence[str], resolved_model: str) -> int:
    for index, model_id in enumerate(models):
        if resolved_model == model_id or resolved_model.startswith(f"{model_id}-"):
            return index
    return 0


def _remaining_models(
    models: Sequence[str],
    resolved_model: str,
) -> list[str]:
    index = _matching_model_index(models, resolved_model)
    return list(models[index + 1 :])


def _error_summary(error: BaseException) -> str:
    status_code = getattr(error, "status_code", None)
    suffix = f" status={status_code}" if status_code else ""
    return f"{type(error).__name__}{suffix}"


class LLMGateway:
    """Provider-neutral workflow facade backed by OpenRouter."""

    def __init__(
        self,
        *,
        tools: Sequence[Any] | None = None,
        client: Any | None = None,
        model_priority: Sequence[str] | None = None,
    ) -> None:
        self._client = client
        configured_models = MODEL_PRIORITY if model_priority is None else model_priority
        normalized_models: list[str] = []
        for raw_model_id in configured_models:
            model_id = str(raw_model_id).strip()
            if not model_id or model_id in normalized_models:
                continue
            normalized_models.append(model_id)
        self.model_priority = tuple(normalized_models)
        if not self.model_priority:
            raise LLMGatewayConfigurationError(
                "The LLM gateway requires at least one configured model."
            )
        for model_id in self.model_priority:
            if not _MODEL_ID_PATTERN.fullmatch(model_id):
                raise LLMGatewayConfigurationError(
                    f"Invalid configured OpenRouter model ID: {model_id!r}"
                )
        self.tools = [
            convert_to_openai_tool(tool)
            for tool in (tools or [])
        ]

    @property
    def client(self) -> Any:
        return self._client or get_shared_client()

    def _request(
        self,
        *,
        messages: Sequence[BaseMessage],
        models: Sequence[str],
        session_id: str | None,
        response_format: dict[str, Any] | None = None,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "messages": serialize_messages(messages),
            "models": list(models),
            "provider": {
                "allow_fallbacks": True,
                "require_parameters": bool(self.tools or response_format),
            },
            "stream": False,
        }
        if session_id:
            kwargs["session_id"] = session_id
        if self.tools:
            kwargs["tools"] = self.tools
            kwargs["tool_choice"] = "auto"
        if response_format:
            kwargs["response_format"] = response_format
        return self.client.chat.send(**kwargs)

    def invoke(
        self,
        messages: Sequence[BaseMessage],
        *,
        preferred_model: str | None = None,
        session_id: str | None = None,
    ) -> AIMessage:
        """Return an AI message, automatically failing over between models."""
        remaining = prioritized_models(
            preferred_model,
            model_priority=self.model_priority,
        )
        preferred = remaining[0]
        request_id = uuid.uuid4().hex

        while remaining:
            attempted = list(remaining)
            logger.info(
                "OpenRouter request request_id=%s session=%s preferred=%s models=%s",
                request_id,
                session_id or "-",
                preferred,
                attempted,
            )
            try:
                response = self._request(
                    messages=messages,
                    models=attempted,
                    session_id=session_id,
                )
                ai_message = response_to_ai_message(response)
            except _UnusableResponseError as exc:
                resolved_model = str(
                    getattr(locals().get("response"), "model", "") or ""
                )
                logger.warning(
                    "OpenRouter unusable response request_id=%s session=%s "
                    "preferred=%s models=%s resolved=%s error=%s",
                    request_id,
                    session_id or "-",
                    preferred,
                    attempted,
                    resolved_model or "unknown",
                    _error_summary(exc),
                )
                remaining = _remaining_models(attempted, resolved_model)
                continue
            except LLMGatewayError:
                raise
            except Exception as exc:
                logger.error(
                    "OpenRouter request failed request_id=%s session=%s "
                    "preferred=%s models=%s error=%s",
                    request_id,
                    session_id or "-",
                    preferred,
                    attempted,
                    _error_summary(exc),
                )
                raise LLMGatewayUnavailableError(
                    "OpenRouter failed after all configured model fallbacks."
                ) from exc

            logger.info(
                "OpenRouter response request_id=%s session=%s preferred=%s "
                "resolved=%s provider_response_id=%s",
                request_id,
                session_id or "-",
                preferred,
                ai_message.response_metadata.get("model") or "unknown",
                ai_message.response_metadata.get("response_id") or "unknown",
            )
            return ai_message

        raise LLMGatewayUnavailableError(
            "Every configured model returned an unusable response."
        )

    def invoke_structured(
        self,
        messages: Sequence[BaseMessage],
        schema: type[_STRUCTURED_MODEL],
        *,
        preferred_model: str | None = None,
        session_id: str | None = None,
    ) -> _STRUCTURED_MODEL:
        """Return a Pydantic-validated JSON Schema response with model failover."""
        if not isinstance(schema, type) or not issubclass(schema, BaseModel):
            raise TypeError("Structured responses require a Pydantic model class.")

        function_schema = convert_to_openai_function(schema, strict=True)
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": str(function_schema["name"])[:64],
                "description": function_schema.get("description", ""),
                "strict": True,
                "schema": function_schema["parameters"],
            },
        }
        remaining = prioritized_models(
            preferred_model,
            model_priority=self.model_priority,
        )
        preferred = remaining[0]
        request_id = uuid.uuid4().hex

        while remaining:
            attempted = list(remaining)
            logger.info(
                "OpenRouter structured request request_id=%s session=%s "
                "preferred=%s models=%s schema=%s",
                request_id,
                session_id or "-",
                preferred,
                attempted,
                schema.__name__,
            )
            try:
                response = self._request(
                    messages=messages,
                    models=attempted,
                    session_id=session_id,
                    response_format=response_format,
                )
                _choice, response_message, resolved_model = _response_parts(response)
                content = _content_text(
                    getattr(response_message, "content", None)
                ).strip()
                if not content:
                    raise _UnusableResponseError(
                        "OpenRouter returned an empty structured response."
                    )
                result = schema.model_validate_json(content)
            except (
                _UnusableResponseError,
                ValidationError,
                json.JSONDecodeError,
            ) as exc:
                resolved_model = str(
                    getattr(locals().get("response"), "model", "") or ""
                )
                logger.warning(
                    "OpenRouter invalid structured response request_id=%s "
                    "session=%s preferred=%s models=%s resolved=%s schema=%s "
                    "error=%s",
                    request_id,
                    session_id or "-",
                    preferred,
                    attempted,
                    resolved_model or "unknown",
                    schema.__name__,
                    _error_summary(exc),
                )
                remaining = _remaining_models(attempted, resolved_model)
                continue
            except LLMGatewayError:
                raise
            except Exception as exc:
                logger.error(
                    "OpenRouter structured request failed request_id=%s "
                    "session=%s preferred=%s models=%s schema=%s error=%s",
                    request_id,
                    session_id or "-",
                    preferred,
                    attempted,
                    schema.__name__,
                    _error_summary(exc),
                )
                raise LLMGatewayUnavailableError(
                    "OpenRouter failed after all configured model fallbacks."
                ) from exc

            logger.info(
                "OpenRouter structured response request_id=%s session=%s "
                "preferred=%s resolved=%s provider_response_id=%s schema=%s",
                request_id,
                session_id or "-",
                preferred,
                resolved_model or "unknown",
                str(getattr(response, "id", "") or "unknown"),
                schema.__name__,
            )
            return result

        raise LLMGatewayUnavailableError(
            f"Every configured model returned an invalid {schema.__name__} response."
        )
