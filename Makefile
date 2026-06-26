.PHONY: prog
.PHONY: run

prog:
	odin build src -out:prog -debug

run: prog
	./prog
