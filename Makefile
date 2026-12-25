.PHONY: up up-logos up-gpu down logs health models download-model test-smoke

-include .env
export

TRANSCRIBER_HOST := $(if $(filter-out 0.0.0.0 ::,$(TRANSCRIBER_BIND)),$(TRANSCRIBER_BIND),127.0.0.1)
BASE_URL := http://$(TRANSCRIBER_HOST):$(TRANSCRIBER_PORT)

up:
	docker compose up -d

up-logos:
	docker compose -f docker-compose.yml -f docker-compose.logos-net.yml up -d

up-gpu:
	docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d

down:
	docker compose -f docker-compose.yml -f docker-compose.logos-net.yml down

logs:
	docker compose logs -f

health:
	@curl -fsS $(BASE_URL)/health && echo ""

models:
	@curl -fsS -H "Authorization: Bearer $(API_KEY)" $(BASE_URL)/v1/models | python3 -m json.tool

download-model:
	@if curl -fsS -o /dev/null -H "Authorization: Bearer $(API_KEY)" "$(BASE_URL)/v1/models/$(WHISPER_MODEL)" 2>/dev/null; then \
		echo "Model '$(WHISPER_MODEL)' is already installed locally."; \
	else \
		echo "Downloading $(WHISPER_MODEL) into speaches container..."; \
		curl -fsS -X POST -H "Authorization: Bearer $(API_KEY)" "$(BASE_URL)/v1/models/$(WHISPER_MODEL)" && echo ""; \
	fi

test-smoke:
	@./scripts/smoke-test.sh $(FILE)
