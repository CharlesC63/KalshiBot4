.PHONY: help install install-dev test test-shared test-agents lint format typecheck clean \
        dev-up dev-down infra-plan infra-apply infra-destroy infra-validate \
        lambda-image-build lambda-image-push alpha-miner-image-build alpha-miner-image-push \
        images-push smoke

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
	@echo ""
	@echo "  lambda-image-push        Build+push Lambda container image to ECR"
	@echo "  alpha-miner-image-push   Build+push alpha miner container image to ECR"
	@echo "  images-push              Push both images"
	@echo ""
	@echo "  smoke          Preflight check: py_compile + import smoke + anchor md5"

smoke:
	bash scripts/preflight.sh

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

# ---------------------------------------------------------------------------
# Container images (Lambda agents + alpha miner).
#
# The build targets produce local images; the push targets resolve the ECR
# repo URL from Terraform outputs, log in, tag, and push. After pushing,
# run `terraform apply -var='lambda_image_tag=<TAG>'` (and/or
# `alpha_miner_image_tag`) to point the functions at the new image.
#
# TAG defaults to the short git sha so images are traceable back to code.
# Override with `make lambda-image-push TAG=hotfix-1` if needed.
# ---------------------------------------------------------------------------

TAG            ?= $(shell git rev-parse --short HEAD)
AWS_REGION     ?= us-east-1
TF_DIR          = infra

lambda-image-build:
	docker build --platform linux/amd64 -f infra/docker/Dockerfile.lambda -t kb4-lambdas:$(TAG) .

lambda-image-push: lambda-image-build
	@REPO=$$(cd $(TF_DIR) && terraform output -raw ecr_lambdas_repository_url) ;\
	REGISTRY=$${REPO%%/*} ;\
	aws ecr get-login-password --region $(AWS_REGION) | docker login --username AWS --password-stdin $$REGISTRY ;\
	docker tag kb4-lambdas:$(TAG) $$REPO:$(TAG) ;\
	docker push $$REPO:$(TAG) ;\
	echo "Pushed $$REPO:$(TAG) — now run: cd infra && terraform apply -var='lambda_image_tag=$(TAG)'"

alpha-miner-image-build:
	docker build --platform linux/amd64 -f infra/docker/Dockerfile.alpha_miner -t kb4-alpha-miner:$(TAG) .

alpha-miner-image-push: alpha-miner-image-build
	@REPO=$$(cd $(TF_DIR) && terraform output -raw ecr_alpha_miner_repository_url) ;\
	REGISTRY=$${REPO%%/*} ;\
	aws ecr get-login-password --region $(AWS_REGION) | docker login --username AWS --password-stdin $$REGISTRY ;\
	docker tag kb4-alpha-miner:$(TAG) $$REPO:$(TAG) ;\
	docker push $$REPO:$(TAG) ;\
	echo "Pushed $$REPO:$(TAG) — now run: cd infra && terraform apply -var='alpha_miner_image_tag=$(TAG)'"

images-push: lambda-image-push alpha-miner-image-push
