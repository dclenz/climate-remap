LATEXMK ?= latexmk

.PHONY: all clean

all: manuscript.pdf paper_v2.pdf literature_review.pdf cell_average_supplement.pdf

%.pdf: %.tex references.bib
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error $<

cell_average_supplement.pdf: cell_average_supplement.tex
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error $<

manuscript.pdf: $(wildcard sections/*.tex)

clean:
	$(LATEXMK) -C manuscript.tex
	$(LATEXMK) -C paper_v2.tex
	$(LATEXMK) -C literature_review.tex
	$(LATEXMK) -C cell_average_supplement.tex
