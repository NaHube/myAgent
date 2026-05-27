import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from myAgent import MyAgent


class FakeTool:
    name = "bash"
    description = "Run a test command."
    parameters = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The command to run.",
            }
        },
        "required": ["command"],
        "additionalProperties": False,
    }
    strict = True

    def __init__(self) -> None:
        self.calls: list[dict[str, str]] = []

    def to_openai_tool(self) -> dict:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "strict": self.strict,
        }

    def execute(self, command: str) -> str:
        self.calls.append({"command": command})
        return "tool-output"


class FailingTool(FakeTool):
    def execute(self, command: str) -> str:
        raise FileNotFoundError("file not found")


class MyAgentTests(unittest.TestCase):
    @patch.dict(
        os.environ,
        {
            "MODEL_ID": "gpt-test",
            "BASE_URL": "https://example.com/v1",
            "API_KEY": "test-key",
        },
        clear=True,
    )
    @patch("myAgent.OpenAI")
    def test_init_loads_settings_from_env(self, openai_cls: Mock) -> None:
        agent = MyAgent(tools=[])

        openai_cls.assert_called_once_with(
            api_key="test-key",
            base_url="https://example.com/v1",
        )
        self.assertEqual(agent.model_id, "gpt-test")
        self.assertEqual(agent.messages, [])
        self.assertEqual(agent.tools, [])

    @patch.dict(
        os.environ,
        {
            "MODEL_ID": "gpt-test",
            "BASE_URL": "https://example.com/v1",
            "API_KEY": "test-key",
        },
        clear=True,
    )
    @patch("myAgent.OpenAI")
    def test_full_message_appends_message_history(self, openai_cls: Mock) -> None:
        agent = MyAgent(tools=[])

        agent.full_message("user", "hello")

        self.assertEqual(
            agent.messages,
            [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "hello"}],
                }
            ],
        )

    @patch.dict(
        os.environ,
        {
            "MODEL_ID": "gpt-test",
            "BASE_URL": "https://example.com/v1",
            "API_KEY": "test-key",
        },
        clear=True,
    )
    @patch("myAgent.OpenAI")
    @patch("builtins.print")
    def test_chat_returns_text_when_model_does_not_call_tools(
        self,
        print_mock: Mock,
        openai_cls: Mock,
    ) -> None:
        fake_client = Mock()
        fake_client.responses.create.return_value = SimpleNamespace(
            output_text="hello back",
            output=[
                SimpleNamespace(
                    type="message",
                    role="assistant",
                    content=[SimpleNamespace(type="output_text", text="hello back")],
                )
            ],
        )
        openai_cls.return_value = fake_client
        tool = FakeTool()
        agent = MyAgent(tools=[tool])

        reply = agent.chat("hello")

        self.assertEqual(reply, "hello back")
        fake_client.responses.create.assert_called_once_with(
            model="gpt-test",
            input=[
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "hello"}],
                }
            ],
            tools=[tool.to_openai_tool()],
            tool_choice="auto",
            parallel_tool_calls=False,
            store=False,
        )
        self.assertEqual(
            agent.messages,
            [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "hello"}],
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "hello back"}],
                },
            ],
        )
        print_mock.assert_called_once_with("hello back")

    @patch.dict(
        os.environ,
        {
            "MODEL_ID": "gpt-test",
            "BASE_URL": "https://example.com/v1",
            "API_KEY": "test-key",
        },
        clear=True,
    )
    @patch("myAgent.OpenAI")
    @patch("builtins.print")
    def test_chat_executes_tool_calls_and_continues_until_text_reply(
        self,
        print_mock: Mock,
        openai_cls: Mock,
    ) -> None:
        fake_client = Mock()
        fake_client.responses.create.side_effect = [
            SimpleNamespace(
                output_text="",
                output=[
                    SimpleNamespace(
                        type="function_call",
                        call_id="call_1",
                        name="bash",
                        arguments='{"command": "echo hi"}',
                    )
                ],
            ),
            SimpleNamespace(
                output_text="done",
                output=[
                    SimpleNamespace(
                        type="message",
                        role="assistant",
                        content=[SimpleNamespace(type="output_text", text="done")],
                    )
                ],
            ),
        ]
        openai_cls.return_value = fake_client
        tool = FakeTool()
        agent = MyAgent(tools=[tool])

        reply = agent.chat("hello")

        self.assertEqual(reply, "done")
        self.assertEqual(tool.calls, [{"command": "echo hi"}])
        self.assertEqual(fake_client.responses.create.call_count, 2)
        self.assertEqual(
            fake_client.responses.create.call_args_list[1].kwargs["input"],
            [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "hello"}],
                },
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "bash",
                    "arguments": '{"command": "echo hi"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "tool-output",
                },
            ],
        )
        self.assertEqual(
            agent.messages,
            [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "hello"}],
                },
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "bash",
                    "arguments": '{"command": "echo hi"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "tool-output",
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "done"}],
                },
            ],
        )
        self.assertEqual(
            [call.args[0] for call in print_mock.call_args_list],
            [
                '[tool] bash {"command": "echo hi"}',
                "[tool result] tool-output",
                "done",
            ],
        )

    @patch.dict(
        os.environ,
        {
            "MODEL_ID": "gpt-test",
            "BASE_URL": "https://example.com/v1",
            "API_KEY": "test-key",
        },
        clear=True,
    )
    @patch("myAgent.OpenAI")
    @patch("builtins.print")
    def test_chat_keeps_running_when_tool_execution_fails(
        self,
        print_mock: Mock,
        openai_cls: Mock,
    ) -> None:
        fake_client = Mock()
        fake_client.responses.create.side_effect = [
            SimpleNamespace(
                output_text="",
                output=[
                    SimpleNamespace(
                        type="function_call",
                        call_id="call_1",
                        name="bash",
                        arguments='{"command": "Get-Content C:\\\\Users\\\\tianhaodong\\\\Desktop\\\\1.txt"}',
                    )
                ],
            ),
            SimpleNamespace(
                output_text="I could not read that file because the tool reported file not found.",
                output=[
                    SimpleNamespace(
                        type="message",
                        role="assistant",
                        content=[
                            SimpleNamespace(
                                type="output_text",
                                text="I could not read that file because the tool reported file not found.",
                            )
                        ],
                    )
                ],
            ),
        ]
        openai_cls.return_value = fake_client
        tool = FailingTool()
        agent = MyAgent(tools=[tool])

        reply = agent.chat("read the file")

        self.assertEqual(
            reply,
            "I could not read that file because the tool reported file not found.",
        )
        self.assertEqual(fake_client.responses.create.call_count, 2)
        self.assertEqual(
            fake_client.responses.create.call_args_list[1].kwargs["input"],
            [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "read the file"}],
                },
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "bash",
                    "arguments": '{"command": "Get-Content C:\\\\Users\\\\tianhaodong\\\\Desktop\\\\1.txt"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": '{"error": "file not found"}',
                },
            ],
        )
        self.assertEqual(
            [call.args[0] for call in print_mock.call_args_list],
            [
                '[tool] bash {"command": "Get-Content C:\\\\Users\\\\tianhaodong\\\\Desktop\\\\1.txt"}',
                '[tool result] {"error": "file not found"}',
                "I could not read that file because the tool reported file not found.",
            ],
        )


if __name__ == "__main__":
    unittest.main()
