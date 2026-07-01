.PHONY: prog
.PHONY: run

prog:
	odin build src -out:prog -debug

release:
	odin build src -out:prog -o:speed

run: prog
	./prog
