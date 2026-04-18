.PHONY: help install install-dev test test-shared test-agents lint format typecheck clean \
        dev-up dev-down infra-plan infra-apply infra-destroy

help:
	@echo "KalshiBot 4.0 — dev commands"
	@echo ""
	@echo "  install        Install package (runtime deps only)"
	@echo "  install-dev    Install package + dev deps in editable mode"
	@echo "  test           Run full test suite"
	@echo "  test-shared    Run shared-lib tests only"
	@echo "  test-agents    Run per-agent tests only"
	@echo "  lint           Ruff lint"
	@echo "  format         Ruff format"
	@echo "  typecheck      mypy"
	@echo "  clean          Remove build artifacts + caches"
	@echo ""
	@echo "  dev-up         Start local Redis + localstack S3 for integration tests"
	@echo "  dev-down       Stop local dev services"
	@echo ""
	@echo "  infra-plan     Terraform plan (staging workspace)"
	@echo "  infra-apply    Terraform apply (staging workspace)"
	@echo "  infra-destroy  Terraform destroy (staging workspace)"

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

test:
	pytest -v

test-shared:
	pytest -v tests/shared/

test-agents:
	pytest -v tests/agents/

lint:
	ruff check src tests

format:
	ruff format src tests

typecheck:
	mypy src

clean:
	rm -rf build dist *.egg-info
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
	find . -type d -name __pycache__ -exec rm -rf {} +

dev-up:
	docker compose -f docker-compose.dev.yml up -d

dev-down:
	docker compose -f docker-compose.dev.yml down

infra-plan:
	cd infra && terraform workspace select staging && terraform plan -var-file=staging.tfvars

infra-apply:
	cd infra && terraform workspace select staging && terraform apply -var-file=staging.tfvars

infra-destroy:
	cd infra && terraform workspace select staging && terraform destroy -var-file=staging.tfvars

infra-validate:
	cd infra && terraform fmt -recursive -check && terraform init -backend=false && terraform validate
