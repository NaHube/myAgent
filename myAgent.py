import copy
import json
import os
from typing import Any

from context import ContextManager
from dotenv import load_dotenv
from openai import OpenAI

from tools import get_default_tools


class MyAgent:
    def __init__(self, tools: list[Any] | None = None) -> None:
        load_dotenv()

        self.model_id = self._require_env("MODEL_ID")
        self.base_url = self._require_env("BASE_URL")
        self.api_key = self._require_env("API_KEY")
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
        )
        self.summary_model_id = self.model_id
        self.summary_prompt = (
            "Summarize the earlier conversation history for future turns. "
            "Preserve user goals, constraints, decisions, unresolved questions, "
            "and important tool results. Keep it concise and factual."
        )
        self.messages: list[dict[str, Any]] = []
        self.tools = list(tools) if tools is not None else get_default_tools()
        self.tool_map = {tool.name: tool for tool in self.tools}
        self.context_manager = ContextManager(
            snip_threshold_tokens=30000,
            summarize_threshold_tokens=60000,
            snip_keep_last_lines=3,
            keep_recent=8,
            summary_request_text="Please use the following summary of earlier context.",
            summarizer=self._summarize_messages,
        )

    def _require_env(self, key: str) -> str:
        value = os.getenv(key)
        if not value:
            raise ValueError(f"Missing required environment variable: {key}")
        return value

    def full_message(self, role: str, content: str) -> None:
        self.messages.append(
            {
                "type": "message",
                "role": role,
                "content": [
                    {
                        "type": "input_text",
                        "text": content,
                    }
                ],
            }
        )

    def add_output_items(self, items: list[dict[str, Any]]) -> None:
        self.messages.extend(copy.deepcopy(items))

    def add_function_output(self, call_id: str, output: str) -> None:
        self.messages.append(
            {
                "type": "function_call_output",
                "call_id": call_id,
                "output": output,
            }
        )

    def get_openai_tools(self) -> list[dict[str, Any]]:
        return [tool.to_openai_tool() for tool in self.tools]

    def _serialize_value(self, value: Any) -> Any:
        if isinstance(value, list):
            return [self._serialize_value(item) for item in value]
        if isinstance(value, dict):
            return {key: self._serialize_value(item) for key, item in value.items()}
        if hasattr(value, "model_dump"):
            return self._serialize_value(value.model_dump(exclude_none=True))
        if hasattr(value, "__dict__"):
            return {
                key: self._serialize_value(item)
                for key, item in vars(value).items()
                if not key.startswith("_")
            }
        return value

    def _serialize_output_items(self, response: Any) -> list[dict[str, Any]]:
        output_items = getattr(response, "output", []) or []
        return [self._serialize_value(item) for item in output_items]

    def _extract_tool_calls(self, output_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [item for item in output_items if item.get("type") == "function_call"]

    def _run_tool_call(self, tool_name: str, arguments: str) -> str:
        tool = self.tool_map.get(tool_name)
        if tool is None:
            return json.dumps({"error": f"Unknown tool requested: {tool_name}"}, ensure_ascii=True)

        try:
            parsed_arguments = json.loads(arguments) if arguments else {}
            result = tool.execute(**parsed_arguments)
        except Exception as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=True)

        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=True)

    def _summarize_messages(self, head_messages: list[dict[str, Any]]) -> str:
        response = self.client.responses.create(
            model=self.summary_model_id,
            input=[
                {
                    "type": "message",
                    "role": "system",
                    "content": [
                        {
                            "type": "input_text",
                            "text": self.summary_prompt,
                        }
                    ],
                },
                *copy.deepcopy(head_messages),
            ],
            store=False,
        )
        summary_text = getattr(response, "output_text", "")
        if not summary_text:
            raise RuntimeError("Responses API returned no summary text.")
        return summary_text

    def compact(self) -> None:
        self.context_manager.summarize(self.messages)

    def chat(self, message: str, max_turns: int | None = None) -> str | None:
        self.full_message("user", message)

        turns = 0

        while True:
            self.context_manager.maybe_compress(self.messages)
            response = self.client.responses.create(
                model=self.model_id,
                input=copy.deepcopy(self.messages),
                tools=self.get_openai_tools(),
                tool_choice="auto",
                parallel_tool_calls=False,
                store=False,
            )
            output_items = self._serialize_output_items(response)
            tool_calls = self._extract_tool_calls(output_items)

            self.add_output_items(output_items)

            if not tool_calls:
                reply = getattr(response, "output_text", "")
                if not reply:
                    raise RuntimeError("Responses API returned no final text reply.")
                print(reply)
                return reply

            for tool_call in tool_calls:
                print(f"[tool] {tool_call['name']} {tool_call['arguments']}")
                tool_result = self._run_tool_call(
                    tool_name=tool_call["name"],
                    arguments=tool_call.get("arguments", ""),
                )
                print(f"[tool result] {tool_result}")
                self.add_function_output(
                    call_id=tool_call["call_id"],
                    output=tool_result,
                )

            turns += 1
            if max_turns is not None and turns >= max_turns:
                raise RuntimeError("Reached max_turns before receiving a final text reply.")
