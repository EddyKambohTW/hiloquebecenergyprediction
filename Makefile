#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = hilo-quebec-energy-prediction
PYTHON_VERSION = 3.12
PYTHON_INTERPRETER = python

#################################################################################
# COMMANDS                                                                      #
#################################################################################

.PHONY: mlflow-up mlflow-down

mlflow-up: ## Start MLflow tracking server via Docker
	docker-compose up -d
	@echo "MLflow server is starting... Access it at http://localhost:5000"

mlflow-down: ## Stop MLflow tracking server
	docker-compose down

.PHONY: docker-build docker-train

docker-build: ## Build the Python training Docker image
	docker build -t hilo-train .

docker-train: ## Run training inside Docker
	docker run --rm --network hilo-quebec-energy-prediction_hilo-network -e MLFLOW_TRACKING_URI="http://mlflow:5000" -v ${PWD}/data:/app/data -v ${PWD}/models:/app/models -v ${PWD}/mlruns:/app/mlruns hilo-train python -m hilo_quebec_energy_prediction.modeling.train

.PHONY: dvc-repro dvc-push dvc-pull

dvc-repro: ## Re-run any pipeline stage whose code or data changed
	dvc repro

dvc-push: ## Upload tracked data/models to the DVC remote (Google Drive)
	dvc push

dvc-pull: ## Download tracked data/models from the DVC remote (Google Drive)
	dvc pull

## Install Python dependencies
.PHONY: requirements
requirements:
	$(PYTHON_INTERPRETER) -m pip install -U pip
	$(PYTHON_INTERPRETER) -m pip install -r requirements.txt
	



## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete


## Lint using ruff (use `make format` to do formatting)
.PHONY: lint
lint:
	ruff format --check
	ruff check

## Format source code with ruff
.PHONY: format
format:
	ruff check --fix
	ruff format





## Set up Python interpreter environment
.PHONY: create_environment
create_environment:
	@bash -c "if [ ! -z `which virtualenvwrapper.sh` ]; then source `which virtualenvwrapper.sh`; mkvirtualenv $(PROJECT_NAME) --python=$(PYTHON_INTERPRETER); else mkvirtualenv.bat $(PROJECT_NAME) --python=$(PYTHON_INTERPRETER); fi"
	@echo ">>> New virtualenv created. Activate with:\nworkon $(PROJECT_NAME)"
	



#################################################################################
# PROJECT RULES                                                                 #
#################################################################################


## Make dataset
.PHONY: data
data: requirements
	$(PYTHON_INTERPRETER) hilo_quebec_energy_prediction/dataset.py

.PHONY: data features

data: ## Download raw data from Hydro-Quebec API
	python -m hilo_quebec_energy_prediction.dataset --limit -1

features: ## Run feature engineering and generate train/test splits
	python -m hilo_quebec_energy_prediction.features

train: ## Train the baseline energy prediction model
	python -m hilo_quebec_energy_prediction.modeling.train

cv: ## Blocked quarterly cross-validation of the baseline model
	python -m hilo_quebec_energy_prediction.modeling.cv

tune:
	python -m hilo_quebec_energy_prediction.modeling.tune --n-trials 50

predict:
	python -m hilo_quebec_energy_prediction.modeling.predict

#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)
