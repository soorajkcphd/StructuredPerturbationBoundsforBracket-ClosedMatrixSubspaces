"""Numerical reference constants in standard Frobenius-orthonormal frames.
Finite-precision SVD values are not interval-certified spectral bounds.
"""
from pathlib import Path
from itertools import combinations
import argparse, math, json
import numpy as np


def comm(a,b): return a@b-b@a

def basis(name,d):
    units=np.eye(d*d).reshape(d*d,d,d)
    if name=="so": mats=(units-units.transpose(0,2,1))/2
    elif name=="sl": mats=units-np.trace(units,axis1=1,axis2=2)[:,None,None]*np.eye(d)/d
    else:
        m=d//2; J=np.block([[np.zeros((m,m)),np.eye(m)],[-np.eye(m),np.zeros((m,m))]])
        mats=(units+J@units.transpose(0,2,1)@J)/2
    u,s,_=np.linalg.svd(mats.reshape(d*d,d*d).T)
    k=np.count_nonzero(s>1e-10)
    return u[:,:k].T.reshape(k,d,d),u[:,k:].T.reshape(d*d-k,d,d)

def compute(output):
    output.mkdir(parents=True,exist_ok=True);rows=[]; arrays={}
    for name,d in [("so",3),("so",4),("so",5),("so",6),("sl",2),("sl",3),("sl",4),("sp",4),("sp",6)]:
        B,F=basis(name,d); k,p=len(B),len(F); pairs=list(combinations(range(k),2))
        c=np.einsum("ijab,lab->ijl",comm(B[:,None],B[None,:]),B)
        columns=[]
        for ell in range(k):
            for q in range(p):
                alpha=np.zeros((k,p));alpha[ell,q]=1
                a=np.einsum("iq,qab->iab",alpha,F)
                full=np.einsum("ijab,mab->ijm",comm(B[:,None],a[None,:])+comm(a[:,None],B[None,:]),F)-np.einsum("ijl,lm->ijm",c,alpha)
                columns.append(np.array([full[i,j] for i,j in pairs]).ravel())
        L=np.array(columns).T
        D=np.array([np.einsum("iab,mab->im",comm(Z,B),F).ravel() for Z in np.eye(d*d).reshape(d*d,d,d)]).T
        sv=np.linalg.svd(L,compute_uv=False);ds=np.linalg.svd(D,compute_uv=False)
        positive=sv[sv>1e-9];dp=ds[ds>1e-9]
        kap=float(positive[-1]);tau=float(dp[-1]) if len(dp) else None
        R=min(1,kap/(48*k));s=R/2 if tau is None else min(R/2,tau/8,tau*tau/(256*math.sqrt(k)))
        row=dict(family=name,d=d,k=k,kappa=kap,tau=tau,R0=R,s0=s,eta=s/(4*math.sqrt(k)),Cdir=2*math.sqrt(k*(k-1)/2)/kap,
                 rank_L=int(len(positive)),rank_D=int(len(dp)),kernel_L=int(k*p-len(positive)),LD_norm=float(np.linalg.norm(L@D)),
                 radius_term="R0/2" if s==R/2 else "tau-dependent")
        assert row["kernel_L"]==row["rank_D"]
        assert row["LD_norm"]<1e-10
        assert np.allclose(B.reshape(k,-1)@B.reshape(k,-1).T,np.eye(k),atol=1e-12)
        key=f"{name}{d}"
        arrays.update({key+"_B":B,key+"_F":F,key+"_L":L,key+"_D":D,key+"_singular_L":sv,key+"_singular_D":ds})
        rows.append(row);print(json.dumps(row),flush=True)
    np.savez_compressed(output/"reference_matrices.npz",**arrays)
    (output/"reference_constants.json").write_text(json.dumps({"method":"floating-point SVD; zero cutoff 1e-9", "numpy":np.__version__, "rows":rows},indent=2)+"\n")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("reference_constants_check"))
    compute(parser.parse_args().output)
