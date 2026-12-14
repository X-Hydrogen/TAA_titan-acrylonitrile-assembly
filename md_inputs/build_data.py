"""Convert the Packmol output to a LAMMPS data file with the study topology."""
import sys, csv, json
from pathlib import Path
import numpy as np

def write_data(dest:Path,T:dict,spec:list,xyz:np.ndarray,box):
    atoms=[];top={k:[] for k in ['Bonds','Angles','Dihedrals']};off=0;mid=0;elements=[]
    for name,count in spec:
        mol=T['molecules'][name]
        for _ in range(count):
            mid+=1;first=off
            for a in mol['atoms']:
                atoms.append([off+1,mid,a['type'],a['q'],*xyz[off]]);elements.append(a['element']);off+=1
            for k in top:
                for row in mol[k]:top[k].append([len(top[k])+1,row[0]]+[int(v)+first for v in row[1:]])
    assert len(xyz)==off
    with dest.open('w') as f:
        f.write('Titan hydrocarbon slab with two AN layers\n\n')
        f.write(f'{off} atoms\n{len(top["Bonds"])} bonds\n{len(top["Angles"])} angles\n{len(top["Dihedrals"])} dihedrals\n0 impropers\n\n9 atom types\n6 bond types\n6 angle types\n3 dihedral types\n\n')
        for (lo,hi),k in zip(box,'xyz'):f.write(f'{lo:.10f} {hi:.10f} {k}lo {k}hi\n')
        for k,vs in T['parameters'].items():f.write('\n'+k+'\n\n'+'\n'.join(' '.join(v) for v in vs)+'\n')
        f.write('\nAtoms # full\n\n')
        for row in atoms:f.write('%d %d %d %.10f %.10f %.10f %.10f\n'%tuple(row))
        for k,vs in top.items():
            if vs:f.write('\n'+k+'\n\n'+'\n'.join(' '.join(map(str,v)) for v in vs)+'\n')
    return elements


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    cell, packed, output = sys.argv[1:]
    if Path(output).exists():
        raise FileExistsError(output)
    with (root/'source_data/cells.csv').open() as f:
        row, = (r for r in csv.DictReader(f) if r['cell'] == cell)
    template = json.loads((root/'forcefield/templates.json').read_text())
    spec = [('CH4',int(row['methane'])), ('C2H6',int(row['ethane'])), ('AN',128)]
    lines = Path(packed).read_text().splitlines()
    sites = [line.split() for line in lines[2:] if line.strip()]
    assert len(sites) == int(row['atoms']) == int(lines[0])
    elements = [a['element'] for key,n in spec for _ in range(n) for a in template['molecules'][key]['atoms']]
    assert elements == [s[0] for s in sites]
    xyz = np.array([s[1:4] for s in sites],float)
    assert np.isfinite(xyz).all()
    write_data(Path(output),template,spec,xyz,[[0,32],[0,32],[-80,80]])
