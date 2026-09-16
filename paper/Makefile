LATEXMK ?= latexmk

.PHONY: all clean

all: manuscript.pdf literature_review.pdf

%.pdf: %.tex references.bib
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error $<

manuscript.pdf: $(wildcard sections/*.tex)

clean:
	$(LATEXMK) -C manuscript.tex
	$(LATEXMK) -C literature_review.tex
