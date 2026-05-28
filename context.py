import re
from typing import Any, Callable


class ContextManager:
    def __init__(
        self,
        snip_threshold_tokens: int = 0,
        summarize_threshold_tokens: int | None = None,
        snip_keep_last_lines: int = 3,
        keep_recent: int = 8,
        summary_request_text: str = "用户请求总结",
        summarizer: Callable[[list[dict[str, Any]]], str] | None = None,
    ) -> None:
        self.snip_threshold_tokens = snip_threshold_tokens
        self.summarize_threshold_tokens = summarize_threshold_tokens
        self.snip_keep_last_lines = snip_keep_last_lines
        self.keep_recent = keep_recent
        self.summary_request_text = summary_request_text
        self.summarizer = summarizer

    def count_text_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(re.findall(r"\S+", text))

    def count_messages_tokens(self, messages: list[dict[str, Any]]) -> int:
        total = 0

        for message in messages:
            message_type = message.get("type")

            if message_type == "message":
                for item in message.get("content", []):
                    if item.get("type") in {"input_text", "output_text"}:
                        total += self.count_text_tokens(item.get("text", ""))
                continue

            if message_type == "function_call":
                total += self.count_text_tokens(message.get("arguments", ""))
                continue

            if message_type == "function_call_output":
                total += self.count_text_tokens(message.get("output", ""))

        return total

    def should_snip(self, messages: list[dict[str, Any]]) -> bool:
        return self.count_messages_tokens(messages) > self.snip_threshold_tokens

    def should_summarize(self, messages: list[dict[str, Any]]) -> bool:
        if self.summarize_threshold_tokens is None:
            return False
        return self.count_messages_tokens(messages) > self.summarize_threshold_tokens

    def should_compress(self, messages: list[dict[str, Any]]) -> bool:
        return self.should_summarize(messages) or self.should_snip(messages)

    def snip(self, messages: list[dict[str, Any]]) -> None:
        for message in messages:
            if message.get("type") != "function_call_output":
                continue

            output = message.get("output")
            if not isinstance(output, str):
                continue

            lines = output.splitlines()
            if len(lines) <= self.snip_keep_last_lines:
                continue

            message["output"] = "\n".join(lines[-self.snip_keep_last_lines :])

    def summarize(self, messages: list[dict[str, Any]]) -> None:
        if self.keep_recent < 0:
            raise ValueError("keep_recent must be non-negative.")

        if self.keep_recent == 0:
            head_messages = list(messages)
            tail_messages: list[dict[str, Any]] = []
        else:
            head_messages = list(messages[:-self.keep_recent])
            tail_messages = list(messages[-self.keep_recent :])

        if not head_messages:
            return

        if self.summarizer is None:
            raise RuntimeError("summarize strategy requires a summarizer callable.")

        summary_text = self.summarizer(head_messages)
        messages.clear()
        messages.append(
            {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": self.summary_request_text,
                    }
                ],
            }
        )
        messages.append(
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": summary_text,
                    }
                ],
            }
        )
        messages.extend(tail_messages)

    def maybe_compress(self, messages: list[dict[str, Any]]) -> None:
        if self.should_summarize(messages):
            self.summarize(messages)
            return

        if self.should_snip(messages):
            self.snip(messages)
