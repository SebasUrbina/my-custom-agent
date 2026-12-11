"""Terminal chat / scripted demo for the APV Investment Advisor.

Examples:
    uv run python scripts/chat.py --customer CL-002
    uv run python scripts/chat.py --customer CL-004 \
        --message "Revisa mi portafolio" --message "Simula un APV de 300 mil"

The session is persisted in SQLite, so `user:` scoped memory (past APV
simulations) is still there in a new session for the same customer.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from google.adk.runners import Runner  # noqa: E402
from google.adk.sessions.sqlite_session_service import SqliteSessionService  # noqa: E402
from google.genai import types  # noqa: E402

from investment_agent.agent import app  # noqa: E402
from investment_agent.data import repository  # noqa: E402


async def _turn(runner: Runner, user_id: str, session_id: str, text: str) -> None:
    print(f"\n🧑 {text}")
    message = types.Content(role="user", parts=[types.Part(text=text)])
    async for event in runner.run_async(
        user_id=user_id, session_id=session_id, new_message=message
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.function_call:
                    print(
                        f"   🔧 {event.author} → {part.function_call.name}({dict(part.function_call.args or {})})"
                    )
        if event.is_final_response() and event.content and event.content.parts:
            text_out = "".join(p.text or "" for p in event.content.parts)
            if text_out.strip():
                print(f"\n🤖 [{event.author}] {text_out}")


async def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--customer", default="CL-001", choices=repository.list_customer_ids())
    parser.add_argument(
        "--message", action="append", help="Scripted message(s); omit for interactive mode"
    )
    parser.add_argument("--db", default="sessions.db")
    args = parser.parse_args()

    runner = Runner(app=app, session_service=SqliteSessionService(db_path=args.db))
    session = await runner.session_service.create_session(app_name=app.name, user_id=args.customer)
    customer = repository.get_customer(args.customer)
    print(f"Sesión {session.id} para {customer['name']} (perfil {customer['risk_level']}/5)")

    if args.message:
        for msg in args.message:
            await _turn(runner, args.customer, session.id, msg)
        return

    print("Escribe 'salir' para terminar.")
    while True:
        try:
            text = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"salir", "exit", "quit"}:
            break
        if text:
            await _turn(runner, args.customer, session.id, text)


if __name__ == "__main__":
    asyncio.run(main())
