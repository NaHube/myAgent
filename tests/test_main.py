import unittest
from unittest.mock import Mock, patch

import main


class MainTests(unittest.TestCase):
    def test_build_parser_help_describes_interactive_usage(self) -> None:
        parser = main.build_parser()
        help_text = parser.format_help()

        self.assertIn("Interactive CLI for myAgent", help_text)
        self.assertIn("--help", help_text)

    @patch("main.MyAgent")
    @patch("builtins.input", side_effect=["quit"])
    @patch("main._render_welcome")
    def test_main_prints_startup_instructions_and_exits_on_quit(
        self,
        render_welcome_mock: Mock,
        input_mock: Mock,
        myagent_cls: Mock,
    ) -> None:
        agent = myagent_cls.return_value

        main.main([])

        myagent_cls.assert_called_once_with()
        render_welcome_mock.assert_called_once()
        input_mock.assert_called_once_with(">> ")
        agent.chat.assert_not_called()

    @patch("main.MyAgent")
    @patch("builtins.input", side_effect=["/help", "quit"])
    @patch("main._render_help")
    def test_main_handles_help_command_locally(
        self,
        render_help_mock: Mock,
        input_mock: Mock,
        myagent_cls: Mock,
    ) -> None:
        agent = myagent_cls.return_value

        main.main([])

        render_help_mock.assert_called_once()
        agent.chat.assert_not_called()
        agent.compact.assert_not_called()
        self.assertEqual(input_mock.call_count, 2)

    @patch("main.MyAgent")
    @patch("builtins.input", side_effect=["/compact", "quit"])
    @patch("main._render_status")
    def test_main_handles_compact_command_locally(
        self,
        render_status_mock: Mock,
        input_mock: Mock,
        myagent_cls: Mock,
    ) -> None:
        agent = myagent_cls.return_value

        main.main([])

        agent.compact.assert_called_once_with()
        agent.chat.assert_not_called()
        render_status_mock.assert_called_once_with("Context compacted.", style="green")
        self.assertEqual(input_mock.call_count, 2)

    @patch("main.MyAgent")
    @patch("builtins.input", side_effect=["/msg", "quit"])
    @patch("main._render_messages")
    def test_main_handles_msg_command_with_formatted_view(
        self,
        render_messages_mock: Mock,
        input_mock: Mock,
        myagent_cls: Mock,
    ) -> None:
        agent = myagent_cls.return_value
        agent.messages = [{"type": "message", "role": "user", "content": []}]

        main.main([])

        render_messages_mock.assert_called_once_with(agent.messages)
        agent.chat.assert_not_called()
        self.assertEqual(input_mock.call_count, 2)

    @patch("main.MyAgent")
    @patch("builtins.input", side_effect=["/msg raw", "quit"])
    @patch("main._render_raw_messages")
    def test_main_handles_msg_raw_command_with_raw_view(
        self,
        render_raw_messages_mock: Mock,
        input_mock: Mock,
        myagent_cls: Mock,
    ) -> None:
        agent = myagent_cls.return_value
        agent.messages = [{"type": "message", "role": "user", "content": []}]

        main.main([])

        render_raw_messages_mock.assert_called_once_with(agent.messages)
        agent.chat.assert_not_called()
        self.assertEqual(input_mock.call_count, 2)

    @patch("main.MyAgent")
    @patch("builtins.input", side_effect=["hello", "quit"])
    @patch("main._render_turn")
    def test_main_still_sends_normal_input_to_agent(
        self,
        render_turn_mock: Mock,
        input_mock: Mock,
        myagent_cls: Mock,
    ) -> None:
        agent = myagent_cls.return_value

        main.main([])

        agent.chat.assert_called_once_with("hello")
        agent.compact.assert_not_called()
        self.assertEqual(render_turn_mock.call_args_list[0].args, (1,))
        self.assertEqual(input_mock.call_count, 2)

    @patch("main.MyAgent")
    def test_main_renders_turn_before_reading_user_message(self, myagent_cls: Mock) -> None:
        agent = myagent_cls.return_value
        events: list[str] = []

        def fake_render_welcome() -> None:
            events.append("welcome")

        def fake_render_turn(turn_number: int) -> None:
            events.append(f"turn:{turn_number}")

        def fake_input(prompt: str) -> str:
            events.append(f"input:{prompt}")
            return "quit" if len([event for event in events if event.startswith("input:")]) > 1 else "hello"

        def fake_chat(message: str) -> None:
            events.append(f"chat:{message}")

        agent.chat.side_effect = fake_chat

        with patch("main._render_welcome", side_effect=fake_render_welcome), patch(
            "main._render_turn", side_effect=fake_render_turn
        ), patch("builtins.input", side_effect=fake_input):
            main.main([])

        self.assertEqual(events[:3], ["welcome", "turn:1", "input:>> "])
        self.assertIn("chat:hello", events)


if __name__ == "__main__":
    unittest.main()
