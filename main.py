"""Production entry point: ADK FastAPI server (REST API + optional dev UI).

Used by the Dockerfile / Cloud Run. Locally you can also simply run
`adk web .` or `adk api_server .` from the repository root.
"""

from __future__ import annotations

import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from google.adk.cli.fast_api import get_fast_api_app

load_dotenv()

AGENTS_DIR = str(Path(__file__).parent)

app = get_fast_api_app(
    agents_dir=AGENTS_DIR,
    # Sessions persist user-scoped memory (e.g. past APV simulations).
    # Use a Cloud SQL / AlloyDB URI in production for durability across instances.
    session_service_uri=os.getenv("SESSION_SERVICE_URI", "sqlite:///./sessions.db"),
    # Long-term memory written by MemoryConsolidationPlugin (background task)
    # and read by PreloadMemoryTool. Unset = in-memory; use
    # "agentengine://<agent_engine_id>" for Vertex AI Memory Bank in production.
    memory_service_uri=os.getenv("MEMORY_SERVICE_URI") or None,
    web=os.getenv("SERVE_WEB_UI", "true").lower() == "true",
    allow_origins=os.getenv("ALLOW_ORIGINS", "*").split(","),
    # Export ADK OpenTelemetry traces/logs to Cloud Trace & Cloud Logging.
    otel_to_cloud=os.getenv("OTEL_TO_CLOUD", "false").lower() == "true",
)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8080")))
