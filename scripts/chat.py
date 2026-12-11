"""Terminal chat / scripted demo for the APV Investment Advisor.

Examples:
    uv run python scripts/chat.py --customer CL-002
    uv run python scripts/chat.py --customer CL-004 \
        --message "Revisa mi portafolio" --message "Simula un APV de 300 mil"

The session is persisted in SQLite, so `user:` scoped memory (past APV
simulations) is still there in a new session for the same customer.
High-stakes actions (APV contribution change requests) pause for an explicit
y/n confirmation in the terminal (Human-in-the-Loop); in scripted mode use
`--approve` / `--reject` to answer automatically.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from google.adk.memory import InMemoryMemoryService  # noqa: E402
from google.adk.runners import Runner  # noqa: E402
from google.adk.sessions.sqlite_session_service import SqliteSessionService  # noqa: E402
from google.genai import types  # noqa: E402

from investment_agent.agent import app  # noqa: E402
from investment_agent.data import repository  # noqa: E402


CONFIRMATION_CALL = "adk_request_confirmation"


def _ask_human(hint: str, auto: bool | None) -> bool:
    print(f"\n⚠️  Confirmación requerida (Human-in-the-Loop):\n   {hint}")
    if auto is not None:
        print(f"   -> respuesta automática: {'sí' if auto else 'no'}")
        return auto
    try:
        return input("   ¿Apruebas? [s/N] ").strip().lower() in {"s", "si", "sí", "y", "yes"}
    except (EOFError, KeyboardInterrupt):
        return False


async def _turn(
    runner: Runner, user_id: str, session_id: str, text: str, auto: bool | None = None
) -> None:
    print(f"\n🧑 {text}")
    message = types.Content(role="user", parts=[types.Part(text=text)])
    while message is not None:
        pending: list[types.Part] = []
        async for event in runner.run_async(
            user_id=user_id, session_id=session_id, new_message=message
        ):
            if event.content and event.content.parts:
                for part in event.content.parts:
                    call = part.function_call
                    if call and call.name == CONFIRMATION_CALL:
                        hint = ((call.args or {}).get("toolConfirmation") or {}).get("hint", "")
                        approved = _ask_human(hint, auto)
                        pending.append(
                            types.Part(
                                function_response=types.FunctionResponse(
                                    id=call.id,
                                    name=CONFIRMATION_CALL,
                                    response={"confirmed": approved},
                                )
                            )
                        )
                    elif call:
                        print(f"   🔧 {event.author} → {call.name}({dict(call.args or {})})")
            if event.is_final_response() and event.content and event.content.parts:
                text_out = "".join(p.text or "" for p in event.content.parts)
                if text_out.strip():
                    print(f"\n🤖 [{event.author}] {text_out}")
        # Resume the paused run with the human decision(s), if any.
        message = types.Content(role="user", parts=pending) if pending else None


async def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--customer", default="CL-001", choices=repository.list_customer_ids())
    parser.add_argument(
        "--message", action="append", help="Scripted message(s); omit for interactive mode"
    )
    parser.add_argument("--db", default="sessions.db")
    hitl = parser.add_mutually_exclusive_group()
    hitl.add_argument("--approve", action="store_true", help="Auto-approve HITL confirmations")
    hitl.add_argument("--reject", action="store_true", help="Auto-reject HITL confirmations")
    args = parser.parse_args()
    auto = True if args.approve else False if args.reject else None

    runner = Runner(
        app=app,
        session_service=SqliteSessionService(db_path=args.db),
        memory_service=InMemoryMemoryService(),
    )
    session = await runner.session_service.create_session(app_name=app.name, user_id=args.customer)
    customer = repository.get_customer(args.customer)
    print(f"Sesión {session.id} para {customer['name']} (perfil {customer['risk_level']}/5)")

    try:
        if args.message:
            for msg in args.message:
                await _turn(runner, args.customer, session.id, msg, auto)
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
                await _turn(runner, args.customer, session.id, text, auto)
    finally:
        # Let background memory consolidation finish before exiting.
        for plugin in app.plugins:
            if hasattr(plugin, "drain"):
                await plugin.drain()
        await runner.close()


if __name__ == "__main__":
    asyncio.run(main())
