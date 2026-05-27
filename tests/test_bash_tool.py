import unittest
from unittest.mock import Mock, patch

from tools.bash import BashTool


class BashToolTests(unittest.TestCase):
    def test_to_openai_tool_returns_function_schema(self) -> None:
        tool = BashTool()

        self.assertEqual(
            tool.to_openai_tool(),
            {
                "type": "function",
                "name": "bash",
                "description": "Run a shell command in the configured working directory.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "The shell command to execute.",
                        }
                    },
                    "required": ["command"],
                    "additionalProperties": False,
                },
                "strict": True,
            },
        )

    @patch("tools.bash.subprocess.run")
    def test_execute_returns_combined_output(self, run_mock: Mock) -> None:
        run_mock.return_value = Mock(stdout="hello\n", stderr="warning\n")
        tool = BashTool()

        result = tool.execute("echo hello")

        self.assertEqual(result, "hello\nwarning")
        run_mock.assert_called_once_with(
            "echo hello",
            shell=True,
            cwd=tool.cwd,
            capture_output=True,
            text=True,
            check=True,
        )

    @patch("tools.bash.subprocess.run")
    def test_execute_raises_runtime_error_when_command_fails(self, run_mock: Mock) -> None:
        run_mock.side_effect = RuntimeError("boom")
        tool = BashTool()

        with self.assertRaises(RuntimeError) as context:
            tool.execute("bad command")

        self.assertEqual(str(context.exception), "boom")


if __name__ == "__main__":
    unittest.main()
