import tempfile
import unittest
from pathlib import Path

from tools import get_default_tools
from tools.read import ReadTool


class ReadToolTests(unittest.TestCase):
    def test_to_openai_tool_returns_function_schema(self) -> None:
        tool = ReadTool()

        self.assertEqual(
            tool.to_openai_tool(),
            {
                "type": "function",
                "name": "read",
                "description": "Read a file by line range with line numbers for large-file pagination.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "The file path to read.",
                        },
                        "offset": {
                            "type": "integer",
                            "description": "The 1-based starting line number to read from. Defaults to 1.",
                            "default": 1,
                        },
                        "limit": {
                            "type": "integer",
                            "description": "The maximum number of lines to read. Defaults to 2000.",
                            "default": 2000,
                        },
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
                "strict": True,
            },
        )

    def test_execute_reads_from_first_line_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "demo.txt"
            path.write_text("alpha\nbeta\ngamma\n")
            tool = ReadTool()

            result = tool.execute(str(path))

        self.assertEqual(result, "1: alpha\n2: beta\n3: gamma")

    def test_execute_reads_requested_window_with_line_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "demo.txt"
            path.write_text("one\ntwo\nthree\nfour\nfive\n")
            tool = ReadTool()

            result = tool.execute(str(path), offset=2, limit=2)

        self.assertEqual(result, "2: two\n3: three")

    def test_default_tools_do_not_include_read_tool(self) -> None:
        tool_names = [tool.name for tool in get_default_tools()]

        self.assertNotIn("read", tool_names)


if __name__ == "__main__":
    unittest.main()
