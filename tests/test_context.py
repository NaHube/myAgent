import unittest

from context import ContextManager


class ContextManagerTests(unittest.TestCase):
    def test_context_manager_exposes_placeholder_compression_api(self) -> None:
        manager = ContextManager()

        self.assertTrue(hasattr(manager, "snip_threshold_tokens"))
        self.assertTrue(hasattr(manager, "summarize_threshold_tokens"))
        self.assertTrue(hasattr(manager, "snip_keep_last_lines"))
        self.assertTrue(hasattr(manager, "keep_recent"))
        self.assertTrue(hasattr(manager, "summary_request_text"))
        self.assertTrue(callable(manager.count_text_tokens))
        self.assertTrue(callable(manager.count_messages_tokens))
        self.assertTrue(callable(manager.should_compress))
        self.assertTrue(callable(manager.should_snip))
        self.assertTrue(callable(manager.should_summarize))
        self.assertTrue(callable(manager.snip))
        self.assertTrue(callable(manager.summarize))
        self.assertTrue(callable(manager.maybe_compress))

    def test_count_messages_tokens_sums_supported_text_fields(self) -> None:
        manager = ContextManager()
        messages = [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hello world"}],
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
                "output": "line1\nline2\nline3",
            },
        ]

        expected = (
            manager.count_text_tokens("hello world")
            + manager.count_text_tokens('{"command": "echo hi"}')
            + manager.count_text_tokens("line1\nline2\nline3")
        )

        self.assertEqual(manager.count_messages_tokens(messages), expected)

    def test_should_snip_only_when_total_tokens_exceeds_threshold(self) -> None:
        messages = [
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "line1\nline2\nline3\nline4",
            }
        ]
        baseline_manager = ContextManager()
        total_tokens = baseline_manager.count_messages_tokens(messages)

        self.assertFalse(
            ContextManager(snip_threshold_tokens=total_tokens).should_snip(messages)
        )
        self.assertTrue(
            ContextManager(snip_threshold_tokens=total_tokens - 1).should_snip(messages)
        )

    def test_snip_keeps_only_last_lines_of_long_tool_output(self) -> None:
        manager = ContextManager(snip_keep_last_lines=3)
        messages = [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "leave me alone"}],
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "line1\nline2\nline3\nline4\nline5",
            },
            {
                "type": "function_call_output",
                "call_id": "call_2",
                "output": "short\noutput",
            },
        ]

        manager.snip(messages)

        self.assertEqual(messages[0]["content"][0]["text"], "leave me alone")
        self.assertEqual(messages[1]["output"], "line3\nline4\nline5")
        self.assertEqual(messages[2]["output"], "short\noutput")

    def test_maybe_compress_only_snips_after_threshold_is_exceeded(self) -> None:
        messages = [
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "line1\nline2\nline3\nline4",
            }
        ]
        baseline_manager = ContextManager()
        total_tokens = baseline_manager.count_messages_tokens(messages)

        no_compress_messages = [
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "line1\nline2\nline3\nline4",
            }
        ]
        ContextManager(
            snip_threshold_tokens=total_tokens,
            snip_keep_last_lines=3,
        ).maybe_compress(no_compress_messages)
        self.assertEqual(no_compress_messages[0]["output"], "line1\nline2\nline3\nline4")

        compress_messages = [
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "line1\nline2\nline3\nline4",
            }
        ]
        ContextManager(
            snip_threshold_tokens=total_tokens - 1,
            snip_keep_last_lines=3,
        ).maybe_compress(compress_messages)
        self.assertEqual(compress_messages[0]["output"], "line2\nline3\nline4")

    def test_summarize_rebuilds_messages_with_summary_and_recent_tail(self) -> None:
        captured_head: list[dict] = []

        def fake_summarizer(head_messages: list[dict]) -> str:
            captured_head.extend(head_messages)
            return "summary text"

        messages = [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": f"msg-{index}"}],
            }
            for index in range(10)
        ]

        manager = ContextManager(
            keep_recent=8,
            summarizer=fake_summarizer,
            summary_request_text="用户请求总结",
        )

        manager.summarize(messages)

        self.assertEqual(len(captured_head), 2)
        self.assertEqual(captured_head[0]["content"][0]["text"], "msg-0")
        self.assertEqual(captured_head[1]["content"][0]["text"], "msg-1")
        self.assertEqual(len(messages), 10)
        self.assertEqual(messages[0]["role"], "user")
        self.assertEqual(messages[0]["content"][0]["text"], "用户请求总结")
        self.assertEqual(messages[1]["role"], "assistant")
        self.assertEqual(messages[1]["content"][0]["text"], "summary text")
        self.assertEqual(
            [message["content"][0]["text"] for message in messages[2:]],
            [f"msg-{index}" for index in range(2, 10)],
        )

    def test_maybe_compress_prefers_summarize_over_snip(self) -> None:
        messages = [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": f"history-{index}"}],
            }
            for index in range(9)
        ]
        messages.append(
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "line1\nline2\nline3\nline4\nline5",
            }
        )
        total_tokens = ContextManager().count_messages_tokens(messages)

        manager = ContextManager(
            snip_threshold_tokens=1,
            summarize_threshold_tokens=total_tokens - 1,
            keep_recent=8,
            summarizer=lambda head_messages: "summary text",
            summary_request_text="用户请求总结",
        )

        manager.maybe_compress(messages)

        self.assertEqual(messages[0]["role"], "user")
        self.assertEqual(messages[1]["role"], "assistant")
        self.assertEqual(messages[1]["content"][0]["text"], "summary text")
        self.assertEqual(messages[-1]["output"], "line1\nline2\nline3\nline4\nline5")

    def test_should_compress_returns_true_when_any_strategy_is_triggered(self) -> None:
        messages = [
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "line1\nline2\nline3\nline4",
            }
        ]
        total_tokens = ContextManager().count_messages_tokens(messages)

        self.assertTrue(
            ContextManager(snip_threshold_tokens=total_tokens - 1).should_compress(messages)
        )
        self.assertTrue(
            ContextManager(summarize_threshold_tokens=total_tokens - 1).should_compress(messages)
        )
        self.assertFalse(
            ContextManager(
                snip_threshold_tokens=total_tokens,
                summarize_threshold_tokens=total_tokens,
            ).should_compress(messages)
        )


if __name__ == "__main__":
    unittest.main()
