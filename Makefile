.PHONY: up up-logos up-gpu build build-logos build-gpu pull pull-gpu down logs health registry models download-model test-smoke

-include .env
export

TRANSCRIBER_HOST := $(if $(filter-out 0.0.0.0 ::,$(TRANSCRIBER_BIND)),$(TRANSCRIBER_BIND),127.0.0.1)
BASE_URL := http://$(TRANSCRIBER_HOST):$(TRANSCRIBER_PORT)
MODEL := $(or $(ASR_MODEL),nvidia/parakeet-tdt-0.6b-v3)

up:
	docker compose up -d --remove-orphans

up-logos:
	docker compose -f docker-compose.yml -f docker-compose.logos-net.yml up -d --remove-orphans

up-gpu:
	docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --remove-orphans

build:
	docker compose up -d --build --remove-orphans

build-logos:
	docker compose -f docker-compose.yml -f docker-compose.logos-net.yml up -d --build --remove-orphans

build-gpu:
	docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build --remove-orphans

pull:
	docker compose pull

pull-gpu:
	docker compose -f docker-compose.yml -f docker-compose.gpu.yml pull

down:
	docker compose -f docker-compose.yml -f docker-compose.logos-net.yml down --remove-orphans

logs:
	docker compose logs -f

health:
	@curl -fsS $(BASE_URL)/health && echo ""

registry:
	@curl -fsS -H "Authorization: Bearer $(API_KEY)" $(BASE_URL)/v1/registry | python3 -m json.tool

models:
	@curl -fsS -H "Authorization: Bearer $(API_KEY)" $(BASE_URL)/v1/models | python3 -m json.tool

download-model:
	@if curl -fsS -o /dev/null -H "Authorization: Bearer $(API_KEY)" "$(BASE_URL)/v1/models/$(MODEL)" 2>/dev/null; then \
		echo "Model '$(MODEL)' is already installed locally."; \
	else \
		echo "Downloading $(MODEL) into logos-transcriber-asr container..."; \
		curl -fsS -X POST -H "Authorization: Bearer $(API_KEY)" "$(BASE_URL)/v1/models/$(MODEL)" | python3 -m json.tool; \
	fi

test-smoke:
	@./scripts/smoke-test.sh $(FILE)
