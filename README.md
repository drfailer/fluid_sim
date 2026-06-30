# fluid_sim

## Run the simulation

```bash
make prog
./prog
```

Output goes to `output/` as VTK `.vti` files.

## Visualize

```bash
pip install pyvista
python script/visualize.py output/ --list-fields
python script/visualize.py output/ --field density
python script/visualize.py output/ --field velocity
python script/visualize.py output/ --field density --animate
python script/visualize.py output/ --field density --opacity-map
```
