import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from pydantic import BaseModel

from workflow.llm_gateway import (
    DEFAULT_MODEL_PRIORITY,
    LLMGateway,
    LLMGatewayConfigurationError,
    LLMGatewayInvalidModelError,
    LLMGatewayUnavailableError,
    load_model_priority,
    prioritized_models,
    serialize_messages,
    validate_model_id,
)


TEST_MODELS = (
    "provider/primary",
    "provider/secondary",
    "provider/tertiary",
)


class StructuredAnswer(BaseModel):
    answer: str


@tool
def read_metric(metric: str) -> str:
    """Read one named test metric."""
    return metric


def completion_response(
    model: str,
    *,
    content: str | None = "ok",
    tool_calls: list[object] | None = None,
    reasoning: str | None = None,
) -> SimpleNamespace:
    message = SimpleNamespace(
        content=content,
        refusal=None,
        tool_calls=tool_calls or [],
        reasoning=reasoning,
        reasoning_details=None,
    )
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=message,
                finish_reason="tool_calls" if tool_calls else "stop",
            )
        ],
        model=model,
        id=f"response-{model}",
        usage=SimpleNamespace(
            model_dump=lambda **_kwargs: {
                "prompt_tokens": 10,
                "completion_tokens": 3,
            }
        ),
    )


def tool_call(
    *,
    arguments: str = '{"metric": "beta"}',
    call_id: str = "call-1",
) -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name="read_metric", arguments=arguments),
    )


def fake_client(side_effect) -> SimpleNamespace:
    return SimpleNamespace(
        chat=SimpleNamespace(send=Mock(side_effect=side_effect)),
    )


class LLMGatewayConfigurationTests(unittest.TestCase):
    def test_default_priority_is_used_when_environment_is_unset(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(load_model_priority(), DEFAULT_MODEL_PRIORITY)

    def test_environment_priority_is_trimmed_and_deduplicated(self):
        with patch.dict(
            os.environ,
            {
                "OPENROUTER_MODEL_PRIORITY": (
                    " vendor/a, vendor/b, vendor/a ,vendor/c "
                )
            },
            clear=True,
        ):
            self.assertEqual(
                load_model_priority(),
                ("vendor/a", "vendor/b", "vendor/c"),
            )

    def test_empty_and_invalid_configuration_are_rejected(self):
        for value in ("", " , , ", "missing-provider-separator"):
            with self.subTest(value=value):
                with self.assertRaises(LLMGatewayConfigurationError):
                    load_model_priority(value)

    def test_unknown_model_is_rejected(self):
        with self.assertRaises(LLMGatewayInvalidModelError):
            validate_model_id(
                "provider/unknown",
                model_priority=TEST_MODELS,
            )

    def test_injected_priority_is_trimmed_deduplicated_and_nonempty(self):
        gateway = LLMGateway(
            client=object(),
            model_priority=(
                " provider/primary ",
                "provider/secondary",
                "provider/primary",
            ),
        )
        self.assertEqual(
            gateway.model_priority,
            ("provider/primary", "provider/secondary"),
        )
        with self.assertRaises(LLMGatewayConfigurationError):
            LLMGateway(client=object(), model_priority=[])

    def test_selected_model_is_first_without_changing_remaining_priority(self):
        self.assertEqual(
            prioritized_models(
                "provider/secondary",
                model_priority=TEST_MODELS,
            ),
            [
                "provider/secondary",
                "provider/primary",
                "provider/tertiary",
            ],
        )


class LLMGatewayInvocationTests(unittest.TestCase):
    def test_request_uses_ordered_models_and_preserves_resolved_metadata(self):
        client = fake_client(
            lambda **_kwargs: completion_response(
                "provider/tertiary",
                content="Fallback succeeded",
                reasoning="internal reasoning",
            )
        )
        gateway = LLMGateway(
            tools=[read_metric],
            client=client,
            model_priority=TEST_MODELS,
        )

        answer = gateway.invoke(
            [
                SystemMessage(content="System rules"),
                HumanMessage(content="Read beta"),
            ],
            preferred_model="provider/secondary",
            session_id="session-123",
        )

        self.assertEqual(answer.content, "Fallback succeeded")
        self.assertEqual(answer.response_metadata["model"], "provider/tertiary")
        self.assertEqual(
            answer.additional_kwargs["reasoning_content"],
            "internal reasoning",
        )
        request = client.chat.send.call_args.kwargs
        self.assertEqual(
            request["models"],
            [
                "provider/secondary",
                "provider/primary",
                "provider/tertiary",
            ],
        )
        self.assertEqual(request["session_id"], "session-123")
        self.assertTrue(request["provider"]["allow_fallbacks"])
        self.assertTrue(request["provider"]["require_parameters"])
        self.assertEqual(request["tool_choice"], "auto")
        self.assertEqual(request["tools"][0]["type"], "function")
        self.assertEqual(
            request["messages"],
            [
                {"role": "system", "content": "System rules"},
                {"role": "user", "content": "Read beta"},
            ],
        )

    def test_tool_call_round_trip_converts_arguments_and_tool_results(self):
        client = fake_client(
            lambda **_kwargs: completion_response(
                "provider/primary",
                content=None,
                tool_calls=[tool_call()],
            )
        )
        gateway = LLMGateway(
            tools=[read_metric],
            client=client,
            model_priority=TEST_MODELS,
        )

        answer = gateway.invoke(
            [HumanMessage(content="Read beta")],
            preferred_model="provider/primary",
            session_id="tool-session",
        )

        self.assertEqual(
            answer.tool_calls,
            [
                {
                    "name": "read_metric",
                    "args": {"metric": "beta"},
                    "id": "call-1",
                    "type": "tool_call",
                }
            ],
        )
        serialized = serialize_messages(
            [
                answer,
                ToolMessage(
                    content='{"beta": 1.1}',
                    tool_call_id="call-1",
                    name="read_metric",
                ),
            ]
        )
        self.assertNotIn("model", serialized[0])
        self.assertEqual(serialized[0]["role"], "assistant")
        self.assertEqual(
            json.loads(serialized[0]["tool_calls"][0]["function"]["arguments"]),
            {"metric": "beta"},
        )
        self.assertEqual(
            serialized[1],
            {
                "role": "tool",
                "content": '{"beta": 1.1}',
                "tool_call_id": "call-1",
            },
        )

    def test_malformed_tool_arguments_retry_after_resolved_model(self):
        client = fake_client(
            [
                completion_response(
                    "provider/primary",
                    content=None,
                    tool_calls=[tool_call(arguments="{malformed")],
                ),
                completion_response(
                    "provider/secondary",
                    content="Recovered",
                ),
            ]
        )
        gateway = LLMGateway(
            tools=[read_metric],
            client=client,
            model_priority=TEST_MODELS[:2],
        )

        answer = gateway.invoke(
            [HumanMessage(content="Read beta")],
            preferred_model="provider/primary",
        )

        self.assertEqual(answer.content, "Recovered")
        self.assertEqual(client.chat.send.call_count, 2)
        self.assertEqual(
            client.chat.send.call_args_list[0].kwargs["models"],
            ["provider/primary", "provider/secondary"],
        )
        self.assertEqual(
            client.chat.send.call_args_list[1].kwargs["models"],
            ["provider/secondary"],
        )

    def test_structured_validation_failure_retries_only_remaining_models(self):
        client = fake_client(
            [
                completion_response(
                    "provider/primary",
                    content='{"wrong_field": "invalid"}',
                ),
                completion_response(
                    "provider/secondary",
                    content='{"answer": "valid"}',
                ),
            ]
        )
        gateway = LLMGateway(
            client=client,
            model_priority=TEST_MODELS[:2],
        )

        answer = gateway.invoke_structured(
            [HumanMessage(content="Return JSON")],
            StructuredAnswer,
            preferred_model="provider/primary",
            session_id="structured-session",
        )

        self.assertEqual(answer, StructuredAnswer(answer="valid"))
        self.assertEqual(client.chat.send.call_count, 2)
        first_request = client.chat.send.call_args_list[0].kwargs
        second_request = client.chat.send.call_args_list[1].kwargs
        self.assertEqual(
            first_request["models"],
            ["provider/primary", "provider/secondary"],
        )
        self.assertEqual(second_request["models"], ["provider/secondary"])
        self.assertTrue(first_request["provider"]["require_parameters"])
        self.assertEqual(
            first_request["response_format"]["type"],
            "json_schema",
        )
        self.assertTrue(
            first_request["response_format"]["json_schema"]["strict"]
        )

    def test_every_unusable_response_raises_gateway_error(self):
        def empty_response(**kwargs):
            return completion_response(kwargs["models"][0], content="")

        client = fake_client(empty_response)
        gateway = LLMGateway(
            client=client,
            model_priority=TEST_MODELS[:2],
        )

        with self.assertRaises(LLMGatewayUnavailableError):
            gateway.invoke(
                [HumanMessage(content="Try all models")],
                preferred_model="provider/primary",
            )

        self.assertEqual(client.chat.send.call_count, 2)

    def test_sdk_failure_is_wrapped_without_exposing_provider_details(self):
        client = fake_client(RuntimeError("secret upstream response body"))
        gateway = LLMGateway(
            client=client,
            model_priority=TEST_MODELS,
        )

        with self.assertRaises(LLMGatewayUnavailableError) as raised:
            gateway.invoke(
                [HumanMessage(content="Hello")],
                preferred_model="provider/primary",
                session_id="failure-session",
            )

        self.assertNotIn("secret upstream response body", str(raised.exception))

    def test_concurrent_sessions_keep_independent_preferred_orders(self):
        def respond(**kwargs):
            return completion_response(
                kwargs["models"][0],
                content=kwargs["session_id"],
            )

        client = fake_client(respond)
        gateway = LLMGateway(
            client=client,
            model_priority=TEST_MODELS,
        )

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(
                    gateway.invoke,
                    [HumanMessage(content="First")],
                    preferred_model="provider/primary",
                    session_id="session-primary",
                ),
                executor.submit(
                    gateway.invoke,
                    [HumanMessage(content="Second")],
                    preferred_model="provider/tertiary",
                    session_id="session-tertiary",
                ),
            ]
        answers = [future.result() for future in futures]

        self.assertEqual(
            {
                answer.content: answer.response_metadata["model"]
                for answer in answers
            },
            {
                "session-primary": "provider/primary",
                "session-tertiary": "provider/tertiary",
            },
        )
        requests_by_session = {
            call.kwargs["session_id"]: call.kwargs["models"]
            for call in client.chat.send.call_args_list
        }
        self.assertEqual(
            requests_by_session["session-primary"],
            [
                "provider/primary",
                "provider/secondary",
                "provider/tertiary",
            ],
        )
        self.assertEqual(
            requests_by_session["session-tertiary"],
            [
                "provider/tertiary",
                "provider/primary",
                "provider/secondary",
            ],
        )


if __name__ == "__main__":
    unittest.main()
