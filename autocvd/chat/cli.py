"""Command-line chat interface for AutoCVD."""

from __future__ import annotations

import argparse
import sys

from autocvd.agent import create_default_session
from autocvd.bridge import DiscoveringGuiControlClient
from autocvd.core.api import AutoCVDSystem


WELCOME = """AutoCVD chat
Type a request in plain English.

Commands:
  /approve   execute the pending hardware action
  /cancel    cancel the pending hardware action
  /clear     reset the conversation
  /exit      leave the chat
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch the AutoCVD chat interface.")
    parser.add_argument("--model", help="OpenAI model name to use for the chat backend.")
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Automatically execute hardware actions without a confirmation step.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Open hardware directly. Use only with the AutoCVD GUI closed.",
    )
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        system = AutoCVDSystem() if args.headless else DiscoveringGuiControlClient()
        session = create_default_session(
            model=args.model,
            auto_approve=args.auto_approve,
            system=system,
        )
    except Exception as exc:
        print(f"[AUTOCVD CHAT ERROR] {exc}")
        return 1

    print(WELCOME)
    while True:
        try:
            user_text = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not user_text:
            continue
        if user_text in {"/exit", "/quit"}:
            return 0
        if user_text == "/approve":
            reply = session.send(approve=True)
        elif user_text == "/cancel":
            reply = session.cancel_pending()
        elif user_text == "/clear":
            reply = session.clear()
        else:
            reply = session.send(user_text)

        print(f"AutoCVD> {reply.text}")
        for note in reply.tool_notes:
            print(f"  tool: {note}")
        if reply.pending_approval and reply.pending_actions:
            print("  pending approval:")
            for action in reply.pending_actions:
                print(f"    - {action}")


if __name__ == "__main__":
    sys.exit(main())
