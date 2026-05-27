import os
import subprocess
from typing import Any


DEFAULT_CWD = os.getcwd()


class BashTool:
    name = "bash"
    description = "Run a shell command in the configured working directory."
    parameters = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The shell command to execute.",
            }
        },
        "required": ["command"],
        "additionalProperties": False,
    }
    strict = True

    def __init__(self, cwd: str | None = None) -> None:
        self.cwd = cwd or DEFAULT_CWD

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "strict": self.strict,
        }

    def execute(self, command: str) -> str:
        try:
            completed = subprocess.run(
                command,
                shell=True,
                cwd=self.cwd,
                capture_output=True,
                text=True,
                check=True,
            )
        except Exception as exc:
            raise exc

        stdout = completed.stdout.rstrip()
        stderr = completed.stderr.rstrip()

        if stdout and stderr:
            return f"{stdout}\n{stderr}"
        if stdout:
            return stdout
        if stderr:
            return stderr
        return ""
