.PHONY: install lint format test eval web api chat docker-build docker-run

install:        ## Install all dependencies (incl. dev)
	uv sync

lint:           ## Static checks
	uv run ruff check .
	uv run ruff format --check .

format:         ## Auto-format
	uv run ruff check --fix .
	uv run ruff format .

test:           ## Hermetic unit + offline end-to-end tests (no API key needed)
	uv run pytest -m "not integration" -q

eval:           ## Agent quality evaluation against Gemini (needs credentials)
	uv run python scripts/build_evalset.py
	uv run pytest -m integration -s -q

web:            ## ADK dev UI with traces: make web [PORT=8000] [HOST=127.0.0.1] [ORIGINS=url]
	uv run adk web . --host $(or $(HOST),127.0.0.1) --port $(or $(PORT),8000) $(if $(ORIGINS),--allow_origins '$(ORIGINS)') --session_service_uri sqlite:///./sessions.db

api:            ## Production-like server (REST + UI) on :8080
	uv run python main.py

chat:           ## Terminal chat as a given customer: make chat CUSTOMER=CL-002
	uv run python scripts/chat.py --customer $(or $(CUSTOMER),CL-001)

docker-build:
	docker build -t apv-investment-agent .

docker-run:
	docker run --rm -p 8080:8080 --env-file .env apv-investment-agent
