.PHONY: prog
.PHONY: run

prog:
	odin build src -out:prog -debug -collection:olib=.. -define:PROFILER_ENABLED=true

release:
	odin build src -out:prog -o:speed -collection:olib=.. -define:PROFILER_ENABLED=true

run: prog
	./prog

view_vel:
	python3 script/visualize.py output --field velocity --animate

view_dens:
	python3 script/visualize.py output --field density --animate
