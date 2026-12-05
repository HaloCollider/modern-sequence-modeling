.PHONY: all figures audit book html pdf clean

QUARTO := $(shell which quarto 2>/dev/null || echo $(HOME)/.local/bin/quarto)

all: figures audit book

figures:
	python3 scripts/build_figures.py

audit:
	python3 scripts/audit_chapters.py

book: figures
	$(QUARTO) render

html: figures
	$(QUARTO) render --to html

pdf: figures
	$(QUARTO) render --to pdf

clean:
	rm -rf _book build/figure_previews figures/*/*.pdf figures/*/*.svg
