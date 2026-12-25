.PHONY: up up-logos up-gpu down logs health models download-model test-smoke

include .env
export

BASE_URL := http://127.0.0.1:$(TRANSCRIBER_PORT)

up:
	docker compose up -d

up-logos:
	docker compose -f docker-compose.yml -f docker-compose.logos-net.yml up -d

up-gpu:
	docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d

down:
	docker compose -f docker-compose.yml -f docker-compose.logos-net.yml down

logs:
	docker compose logs -f transcriber

health:
	@curl -fsS $(BASE_URL)/health && echo ""

models:
	@curl -fsS -H "Authorization: Bearer $(API_KEY)" $(BASE_URL)/v1/models | python3 -m json.tool

download-model:
	@echo "Downloading $(WHISPER_MODEL) into transcriber container..."
	@curl -fsS -X POST -H "Authorization: Bearer $(API_KEY)" "$(BASE_URL)/v1/models/$(WHISPER_MODEL)" && echo ""

test-smoke:
	@./scripts/smoke-test.sh $(FILE)
