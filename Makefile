# mb-04 RAG vs fine-tune — developer targets
.PHONY: setup infra down run test validate validate-submission clean

PY ?= python3
VENV := .venv
BIN := $(VENV)/bin

setup:  ## create venv + install pinned deps + seed .env
	$(PY) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt
	@test -f .env || cp .env.example .env
	@echo "setup done. activate with: source $(BIN)/activate"

infra:  ## OPTIONAL: start Qdrant + MinIO (starter store is SQLite, no docker needed)
	docker compose up -d

down:   ## stop optional infra
	docker compose down

run:    ## run the full compare + eval + recommend over the sample QA set (offline)
	BEDROCK_OFFLINE=1 $(BIN)/python -c "from app.store import load_qa_set; \
from app.compare import evaluate, recommend; \
qa=load_qa_set('data/sample/qa_set.jsonl'); \
reps={'rag':evaluate('rag',qa),'specialized':evaluate('specialized',qa)}; \
d=recommend(reps); print('RECOMMENDED:', d.recommended); print(d.rationale); print(d.cost_model)"

test:   ## run contract tests offline (no AWS creds)
	BEDROCK_OFFLINE=1 $(BIN)/pytest -q

validate:            ## run the starter validation gate
	sh scripts/validate.sh --starter

validate-submission: ## run the submission completeness gate (run before opening a PR)
	sh scripts/validate.sh --submission

clean:
	rm -rf $(VENV) .pytest_cache **/__pycache__ data/index.db
