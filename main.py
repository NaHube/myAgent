import argparse
import json
from collections.abc import Sequence
from typing import Any

from myAgent import MyAgent
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule


console = Console()


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(description="Interactive CLI for myAgent")


def _render_welcome() -> None:
    console.print(
        Panel(
            "Type a message and press Enter.\n"
            "Use /help to list commands.\n"
            "Type 'exit' or 'quit' to stop.",
            title="myAgent interactive CLI",
            border_style="cyan",
        )
    )


def _render_help() -> None:
    console.print(
        Panel(
            "Commands:\n"
            "  /help     Show this help\n"
            "  /compact  Compress conversation context\n"
            "  /msg      Show formatted messages\n"
            "  /msg raw  Show raw messages\n"
            "  quit      Exit myAgent",
            title="Help",
            border_style="blue",
        )
    )


def _render_status(message: str, style: str = "green") -> None:
    console.print(Panel(message, border_style=style))


def _render_turn(turn_number: int) -> None:
    console.print(Rule(f"Turn {turn_number}", style="dim"))


def _render_messages(messages: list[dict[str, Any]]) -> None:
    if not messages:
        _render_status("No messages yet.", style="yellow")
        return

    formatted_items: list[str] = []
    for index, message in enumerate(messages, start=1):
        message_type = message.get("type", "unknown")
        role = message.get("role", "-")
        lines = [f"[{index}] type={message_type} role={role}"]

        if message_type == "message":
            for item in message.get("content", []):
                item_type = item.get("type", "unknown")
                text = item.get("text", "")
                lines.append(f"  - {item_type}: {text}")
        elif message_type == "function_call":
            lines.append(f"  - name: {message.get('name', '')}")
            lines.append(f"  - arguments: {message.get('arguments', '')}")
        elif message_type == "function_call_output":
            lines.append(f"  - output: {message.get('output', '')}")

        formatted_items.append("\n".join(lines))

    console.print(
        Panel(
            "\n\n".join(formatted_items),
            title=f"Messages ({len(messages)})",
            border_style="magenta",
        )
    )


def _render_raw_messages(messages: list[dict[str, Any]]) -> None:
    console.print(
        Panel(
            json.dumps(messages, ensure_ascii=False, indent=2),
            title=f"Raw Messages ({len(messages)})",
            border_style="magenta",
        )
    )


def _handle_command(agent: MyAgent, user_input: str) -> bool:
    if user_input == "/help":
        _render_help()
        return True

    if user_input == "/compact":
        agent.compact()
        _render_status("Context compacted.", style="green")
        return True

    if user_input == "/msg":
        _render_messages(agent.messages)
        return True

    if user_input == "/msg raw":
        _render_raw_messages(agent.messages)
        return True

    return False


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    parser.parse_args(list(argv) if argv is not None else None)

    agent = MyAgent()
    _render_welcome()
    turn_number = 1

    while True:
        _render_turn(turn_number)
        user_input = input(">> ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if _handle_command(agent, user_input):
            continue
        agent.chat(user_input)
        turn_number += 1


if __name__ == "__main__":
    main()
