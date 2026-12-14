"""Expand original numbered 100 ps production decks. Does not run LAMMPS."""
from pathlib import Path
import sys

family, dest = sys.argv[1:]
assert family in ('M','I')
folder = Path(__file__).resolve().parent/'production'/family
output = Path(dest)
output.mkdir(exist_ok=True)
for k in range(1,101):
    text = (folder/('first.inp' if k==1 else 'subsequent.inp')).read_text()
    with (output/f'block_{k:03d}.inp').open('x') as f:
        f.write(text.format(previous=f'{k-1:03d}', block=f'{k:03d}'))
