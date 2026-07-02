.PHONY: prog
.PHONY: run

prog:
	odin build src -out:prog -debug -collection:olib=.. -define:PROFILER_ENABLED=true

release:
	odin build src -out:prog -o:speed -collection:olib=.. -define:PROFILER_ENABLED=true

run: prog
	./prog
