from pathlib import Path
from typing import Any


class ReadTool:
    name = "read"
    description = "Read a file by line range with line numbers for large-file pagination."
    parameters = {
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
    }
    strict = True

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "strict": self.strict,
        }

    def execute(self, path: str, offset: int = 1, limit: int = 2000) -> str:
        file_path = Path(path)
        text = file_path.read_text()
        lines = text.splitlines()

        start = max(offset - 1, 0)
        chunk = lines[start : start + limit]

        numbered_lines = [
            f"{start + index + 1}: {line}"
            for index, line in enumerate(chunk)
        ]
        return "\n".join(numbered_lines)
