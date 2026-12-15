#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = cembio-range-expansion
PYTHON_VERSION = 3.11
PYTHON_INTERPRETER = python

#################################################################################
# COMMANDS                                                                      #
#################################################################################


## Install Python Dependencies
.PHONY: requirements
requirements:
	$(PYTHON_INTERPRETER) -m pip install -U pip
	$(PYTHON_INTERPRETER) -m pip install -r requirements.txt
	



## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete

## Lint using flake8 and black (use `make format` to do formatting)
.PHONY: lint
lint:
	flake8 src
	isort --check --diff --profile black src
	black --check --config pyproject.toml src

## Format source code with black
.PHONY: format
format:
	black --config pyproject.toml src




## Set up python interpreter environment
.PHONY: create_environment
create_environment:
	conda env create -f environment.yml
	conda env create -f environment-wormyolo.yml
	@echo ">>> conda envs created. Activate with: conda activate $(PROJECT_NAME)  (or: conda activate wormyolo)"


## Build the reaction-diffusion solvers used by the 3.xx notebooks (g++ -O3, C++17)
RD = src/ReactionDiffusion
SOLVERS = range_expansion_2sp_strang_k_only_no_density_cap range_expansion_3sp_strang_no_density_cap \
	range_expansion_2sp_strang range_expansion_2sp_strang_k_only
.PHONY: solver
solver:
	$(foreach s,$(SOLVERS),g++ -O3 -std=c++17 $(RD)/src/$(s).cpp -o $(RD)/$(s).exe &&) true
	g++ -O3 -std=c++17 $(RD)/src/range_expansion_2sp_adaptive.cpp -o $(RD)/range_expansion_2sp.exe


#################################################################################
# PROJECT RULES                                                                 #
#################################################################################


## Make Dataset
.PHONY: data
data: requirements
	$(PYTHON_INTERPRETER) src/dataset.py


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
