"""LangChain-to-OpenRouter gateway with ordered model failover."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, TypeVar

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    ToolMessage,
    convert_to_openai_messages,
)
from langchain_core.utils.function_calling import (
    convert_to_openai_function,
    convert_to_openai_tool,
)
from openrouter import OpenRouter
from openrouter.utils import BackoffStrategy, RetryConfig
from pydantic import BaseModel, ValidationError
'''
note from bisho :
openrouter it self handle porvider/model availability fallback, the Gateway handle semantic response quality fallback.
'''
load_dotenv()
logger = logging.getLogger(__name__)

DEFAULT_MODEL_PRIORITY = (
    "deepseek/deepseek-v4-flash",
    "xiaomi/mimo-v2.5",
    "deepseek/deepseek-v4-pro",
    "tencent/hy3",
)
MODEL_LABELS = {
    "deepseek/deepseek-v4-flash": "DeepSeek V4 Flash",
    "xiaomi/mimo-v2.5": "Xiaomi MiMo V2.5",
    "deepseek/deepseek-v4-pro": "DeepSeek V4 Pro",
    "tencent/hy3": "Tencent HY3",
}
MODEL_PATTERN = re.compile(r"^[A-Za-z0-9._~:-]+/[A-Za-z0-9._~:-]+$")
T = TypeVar("T")
SchemaT = TypeVar("SchemaT", bound=BaseModel)


class LLMGatewayError(RuntimeError):
    pass


class LLMGatewayConfigurationError(LLMGatewayError):
    pass


class LLMGatewayInvalidModelError(LLMGatewayError):
    pass


class LLMGatewayUnavailableError(LLMGatewayError):
    pass


class _UnusableResponse(ValueError):
    pass


def _normalize_models(values: Iterable[Any]) -> tuple[str, ...]:
    models: list[str] = []
    for value in values:
        model = str(value).strip()
        if not model or model in models:
            continue
        if not MODEL_PATTERN.fullmatch(model):
            raise LLMGatewayConfigurationError(
                f"Invalid OpenRouter model ID: {model!r}"
            )
        models.append(model)
    if not models:
        raise LLMGatewayConfigurationError(
            "At least one OpenRouter provider/model ID is required."
        )
    return tuple(models)


def load_model_priority(raw_value: str | None = None) -> tuple[str, ...]:
    raw = os.getenv("OPENROUTER_MODEL_PRIORITY") if raw_value is None else raw_value
    return DEFAULT_MODEL_PRIORITY if raw is None else _normalize_models(raw.split(","))


MODEL_PRIORITY = load_model_priority()


def validate_model_id(
    model_id: str | None,
    *,
    model_priority: Sequence[str] = MODEL_PRIORITY,
) -> str:
    model = model_id or model_priority[0]
    if model not in model_priority:
        raise LLMGatewayInvalidModelError(
            f"Model {model!r} is not in the configured OpenRouter allowlist."
        )
    return model


def prioritized_models(
    preferred_model: str | None = None,
    *,
    model_priority: Sequence[str] = MODEL_PRIORITY,
) -> list[str]:
    preferred = validate_model_id(preferred_model, model_priority=model_priority)
    return [preferred, *(model for model in model_priority if model != preferred)]


def model_label(model_id: str) -> str:
    if model_id in MODEL_LABELS:
        return MODEL_LABELS[model_id]
    return model_id.replace("/", " ").replace("-", " ").replace("_", " ").title()


def configured_model_catalog() -> dict[str, Any]:
    return {
        "default_model_id": MODEL_PRIORITY[0],
        "models": [
            {"id": model, "label": model_label(model), "priority": priority}
            for priority, model in enumerate(MODEL_PRIORITY, 1)
        ],
    }


_shared_client: OpenRouter | None = None
_client_lock = threading.Lock()


def get_shared_client() -> OpenRouter:
    global _shared_client
    if _shared_client is None:
        with _client_lock:
            if _shared_client is None:
                api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
                if not api_key:
                    raise LLMGatewayConfigurationError(
                        "OPENROUTER_API_KEY is required before making LLM requests."
                    )
                retry = RetryConfig(
                    strategy="backoff",
                    backoff=BackoffStrategy(300, 300, 1.0, 250, jitter_ms=0),
                    retry_connection_errors=True,
                    status_codes_override=["408", "429", "5XX"],
                )
                _shared_client = OpenRouter(
                    api_key=api_key,
                    http_referer=os.getenv("OPENROUTER_HTTP_REFERER") or None,
                    x_open_router_title=os.getenv("OPENROUTER_APP_TITLE") or None,
                    retry_config=retry,
                    timeout_ms=180_000,
                )
    return _shared_client


def close_shared_client() -> None:
    global _shared_client
    with _client_lock:
        client, _shared_client = _shared_client, None
    if client:
        client.__exit__(None, None, None)


def _dump(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", by_alias=True, exclude_none=True)
    if isinstance(value, Mapping):
        return {str(key): _dump(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_dump(item) for item in value]
    return value


def serialize_messages(messages: Iterable[BaseMessage]) -> list[dict[str, Any]]:
    source = list(messages)
    converted = convert_to_openai_messages(source)
    payloads = converted if isinstance(converted, list) else [converted]
    for message, payload in zip(source, payloads):
        if isinstance(message, ToolMessage):
            payload.pop("name", None)
        if isinstance(message, AIMessage):
            reasoning = (
                message.additional_kwargs.get("reasoning")
                or message.additional_kwargs.get("reasoning_content")
            )
            if reasoning:
                payload["reasoning"] = reasoning
            if details := message.additional_kwargs.get("reasoning_details"):
                payload["reasoning_details"] = _dump(details)
            if refusal := message.additional_kwargs.get("refusal"):
                payload["refusal"] = refusal
    return payloads


def _choice(response: Any) -> Any:
    choices = getattr(response, "choices", None)
    if not choices or getattr(choices[0], "message", None) is None:
        raise _UnusableResponse("OpenRouter returned no assistant message.")
    return choices[0]


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)
    parts = []
    for block in map(_dump, content):
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, Mapping):
            if text := block.get("text") or block.get("content"):
                parts.append(str(text))
    return "\n".join(parts)


def _parse_ai(response: Any) -> AIMessage:
    choice = _choice(response)
    message = choice.message
    content = _text(getattr(message, "content", None)).strip()
    refusal = _text(getattr(message, "refusal", None)).strip()
    tool_calls = []
    for call in getattr(message, "tool_calls", None) or []:
        function = getattr(call, "function", None)
        call_id = str(getattr(call, "id", "") or "")
        name = str(getattr(function, "name", "") or "")
        args = getattr(function, "arguments", "") or "{}"
        args = json.loads(args) if isinstance(args, str) else args
        if not call_id or not name or not isinstance(args, dict):
            raise _UnusableResponse("OpenRouter returned an invalid tool call.")
        tool_calls.append({"id": call_id, "name": name, "args": args})

    content = content or refusal
    if not content and not tool_calls:
        raise _UnusableResponse("OpenRouter returned an empty response.")

    extra = {}
    if reasoning := getattr(message, "reasoning", None):
        extra["reasoning_content"] = str(reasoning)
    if details := getattr(message, "reasoning_details", None):
        extra["reasoning_details"] = _dump(details)
    if refusal:
        extra["refusal"] = refusal

    metadata = {
        "model": str(getattr(response, "model", "") or ""),
        "response_id": str(getattr(response, "id", "") or ""),
        "finish_reason": _dump(getattr(choice, "finish_reason", None)),
    }
    if usage := _dump(getattr(response, "usage", None)):
        metadata["usage"] = usage
    return AIMessage(
        content=content,
        tool_calls=tool_calls,
        additional_kwargs=extra,
        response_metadata=metadata,
    )


def _error_name(error: BaseException) -> str:
    status = getattr(error, "status_code", None)
    return f"{type(error).__name__}{f' status={status}' if status else ''}"


class LLMGateway:
    def __init__(
        self,
        *,
        tools: Sequence[Any] | None = None,
        client: Any | None = None,
        model_priority: Sequence[str] | None = None,
    ) -> None:
        self._client = client
        self.model_priority = _normalize_models(
            MODEL_PRIORITY if model_priority is None else model_priority
        )
        self.tools = [convert_to_openai_tool(tool) for tool in tools or ()]

    @property
    def client(self) -> Any:
        return self._client or get_shared_client()

    def _request(
        self,
        messages: Sequence[BaseMessage],
        models: Sequence[str],
        session_id: str | None,
        response_format: dict[str, Any] | None,
    ) -> Any:
        request = {
            "messages": serialize_messages(messages),
            "models": list(models),
            "provider": {
                "allow_fallbacks": True,
                "require_parameters": bool(self.tools or response_format),
            },
            "stream": False,
        }
        if session_id:
            request["session_id"] = session_id
        if self.tools:
            request.update(tools=self.tools, tool_choice="auto")
        if response_format:
            request["response_format"] = response_format
        return self.client.chat.send(**request)

    def _run(
        self,
        messages: Sequence[BaseMessage],
        parser: Callable[[Any], T],
        preferred_model: str | None,
        session_id: str | None,
        response_format: dict[str, Any] | None = None,
    ) -> T:
        models = prioritized_models(
            preferred_model,
            model_priority=self.model_priority,
        )
        preferred, request_id = models[0], uuid.uuid4().hex
        while models:
            attempted = list(models)
            logger.info(
                "OpenRouter request id=%s session=%s preferred=%s models=%s",
                request_id,
                session_id or "-",
                preferred,
                attempted,
            )
            try:
                response = self._request(
                    messages,
                    attempted,
                    session_id,
                    response_format,
                )
                result = parser(response)
            except (_UnusableResponse, ValidationError, json.JSONDecodeError) as exc:
                resolved = str(getattr(locals().get("response"), "model", "") or "")
                index = next(
                    (
                        index
                        for index, model in enumerate(attempted)
                        if resolved == model or resolved.startswith(f"{model}-")
                    ),
                    0,
                )
                models = attempted[index + 1 :]
                logger.warning(
                    "OpenRouter unusable id=%s session=%s resolved=%s error=%s",
                    request_id,
                    session_id or "-",
                    resolved or "unknown",
                    _error_name(exc),
                )
                continue
            except LLMGatewayError:
                raise
            except Exception as exc:
                logger.error(
                    "OpenRouter failed id=%s session=%s models=%s error=%s",
                    request_id,
                    session_id or "-",
                    attempted,
                    _error_name(exc),
                )
                raise LLMGatewayUnavailableError(
                    "OpenRouter failed after all configured model fallbacks."
                ) from exc
            logger.info(
                "OpenRouter response id=%s session=%s preferred=%s resolved=%s",
                request_id,
                session_id or "-",
                preferred,
                getattr(response, "model", None) or "unknown",
            )
            return result
        raise LLMGatewayUnavailableError(
            "Every configured model returned an unusable response."
        )

    def invoke(
        self,
        messages: Sequence[BaseMessage],
        *,
        preferred_model: str | None = None,
        session_id: str | None = None,
    ) -> AIMessage:
        return self._run(messages, _parse_ai, preferred_model, session_id)

    def invoke_structured(
        self,
        messages: Sequence[BaseMessage],
        schema: type[SchemaT],
        *,
        preferred_model: str | None = None,
        session_id: str | None = None,
    ) -> SchemaT:
        if not isinstance(schema, type) or not issubclass(schema, BaseModel):
            raise TypeError("Structured responses require a Pydantic model class.")
        function = convert_to_openai_function(schema, strict=True)
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": str(function["name"])[:64],
                "description": function.get("description", ""),
                "strict": True,
                "schema": function["parameters"],
            },
        }

        def parse(response: Any) -> SchemaT:
            content = _text(getattr(_choice(response).message, "content", None))
            return schema.model_validate_json(content)

        return self._run(
            messages,
            parse,
            preferred_model,
            session_id,
            response_format,
        )
