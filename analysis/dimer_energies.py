"""Check frozen AN pair energies against the released FF and CP data."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
COULOMB=332.06371  # LAMMPS real units, dielectric 1
EA_TO_DEBYE=4.80320471257
EH_TO_KCAL=627.5094740631

def ranks(x):
    # No tied energies occur in these records; retain correct average ranks.
    y=np.asarray(x);out=np.zeros(len(y));order=np.argsort(y)
    for val in np.unique(y):
        ix=np.flatnonzero(y[order]==val);out[order[ix]]=ix.mean()+1
    return out
def stats(q,f):
    q=np.asarray(q);f=np.asarray(f);d=f-q
    return dict(n=len(q),mean_signed_FF_minus_QM_kcal_mol=float(d.mean()),
        MAE_kcal_mol=float(abs(d).mean()),RMSE_kcal_mol=float(np.sqrt(np.mean(d*d))),
        max_absolute_error_kcal_mol=float(abs(d).max()),
        Pearson_r=float(np.corrcoef(q,f)[0,1]),Spearman_r=float(np.corrcoef(ranks(q),ranks(f))[0,1]),
        QM_negative=int(np.sum(q<0)),FF_negative=int(np.sum(f<0)),
        sign_disagreements=int(np.sum((q<0)!=(f<0))),
        QM_range_kcal_mol=[float(q.min()),float(q.max())],FF_range_kcal_mol=[float(f.min()),float(f.max())])
def energy(x,charges,eps,sig):
    d=np.linalg.norm(x[:7,None]-x[None,7:],axis=-1)
    lj12=4*np.sqrt(eps[:7,None]*eps[None,7:])*(np.sqrt(sig[:7,None]*sig[None,7:])/d)**12
    lj6=-4*np.sqrt(eps[:7,None]*eps[None,7:])*(np.sqrt(sig[:7,None]*sig[None,7:])/d)**6
    c=COULOMB*charges[:7,None]*charges[None,7:]/d
    return d,c,lj12,lj6


if __name__ == '__main__':
    model=json.loads((root/'forcefield/templates.json').read_text())
    atom=model['molecules']['AN']['atoms']*2
    charges=np.array([s['q'] for s in atom])
    lj={int(k):(float(e),float(s)) for k,e,s in model['parameters']['Pair Coeffs']}
    eps,sig=np.array([lj[s['type']] for s in atom]).T
    data=pd.read_csv(root/'dft/fig5_AN_AN.csv')
    for row in data.itertuples():
        xyz=np.loadtxt(root/'dft/AN_AN'/row.id/'geometry.xyz',skiprows=2,usecols=(1,2,3))
        d,c,lj12,lj6=energy(xyz,charges,eps,sig)
        ff=c.sum()+(lj12+lj6)[d<8].sum()
        cp=EH_TO_KCAL*(row.E_AB_Eh-row.E_A_ghostB_Eh-row.E_B_ghostA_Eh)
        assert abs(ff-row.FF_total_cut8_kcal_mol)<1e-7
        assert abs(cp-row.QM_CP_kcal_mol)<1e-7
    print('AN pairs',stats(data.QM_CP_kcal_mol,data.FF_total_cut8_kcal_mol))
    solvent=pd.read_csv(root/'dft/fig5_AN_solvent.csv')
    for name,block in solvent.groupby('fragment_B'):
        print(name,stats(block.CP_PBE0_D4_def2_TZVPP_kcal_mol,block.FF_interaction_kcal_mol))
