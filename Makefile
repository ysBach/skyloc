DOCS_DIR := docs/quarto
DOCS_PYTHON ?= $(CURDIR)/.venv-docs/bin/python
DOCS_ENV = PYTHONPATH="$(CURDIR)/src$${PYTHONPATH:+:$$PYTHONPATH}" MPLBACKEND=module://matplotlib_inline.backend_inline QUARTO_PYTHON="$(DOCS_PYTHON)"

.PHONY: docs-api docs-notebooks docs-render docs-build docs-preview

docs-api:
	cd $(DOCS_DIR) && $(DOCS_ENV) "$(DOCS_PYTHON)" -m quartodoc build
	"$(DOCS_PYTHON)" docs/normalize_api.py $(DOCS_DIR)/api

docs-notebooks:
	"$(DOCS_PYTHON)" docs/stage_notebooks.py

docs-render: docs-api docs-notebooks
	cd $(DOCS_DIR) && $(DOCS_ENV) quarto render

docs-build: docs-render

docs-preview: docs-api docs-notebooks
	cd $(DOCS_DIR) && $(DOCS_ENV) quarto preview
