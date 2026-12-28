"""Reconstruct both continuous designs in Example 4 from the fixed conditional
arrays. Verify the marginal LP and the chosen vertex with rational arithmetic.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, product
from math import prod, lcm
from pathlib import Path
import argparse, csv
import numpy as np
import pandas as pd
from scipy.optimize import linprog
import sympy as sp

SOURCE=Path(__file__).resolve().parent/'Designs'/'Section43'
DIMS=[[3,1],[2,1],[8,1],[2,1,1,1],[2,2,3,1,1]]
LEVELS=[['on','off']]*3+[['SD','SS','Std','off'],['MU','CM','CO','AT','None']]

def inputs(file):
    with (SOURCE/file).open(newline='') as f:
        rows=csv.reader(f)
        next(rows)
        return list(rows)

def labels(row):
    sid,b,m,*a=map(int,row)
    s1,s2,s3,l1,l2,wd,rate,shape,sd,mu,cm,co1,co2=a
    assert s3==-s1*s2
    return list(map(str,[s1,s2,s3]))+[
        ['~','0.5','0.8'][l1],['~','1','5'][l2],['~','0.00001','1'][wd],
        str(shape or '~'),['~','0','0.8'][rate],*(['~','0','1'][j] for j in [sd,mu,cm,co1,co2])]

def run(out):
    out.mkdir(parents=True,exist_ok=True)
    raw=inputs('branch_inputs.csv')
    b=np.array([list(map(int,r[1:6])) for r in raw])-1
    w=[prod(F(d[i],sum(d)) for d,i in zip(DIMS,g)) for g in b]
    assert len(set(map(tuple,b)))==160 and sum(w)==1
    h=np.array([((b[:,i]==a)&(b[:,j]==c)).astype(int) for i,j in combinations(range(5),2)
                for a,c in product(range(len(DIMS[i])),range(len(DIMS[j])))])
    target=h@np.array(w,dtype=object)
    # Use the original decimal input to choose a vertex of this nonunique LP.
    vals=pd.read_csv(SOURCE/'branch_inputs.csv').product_float.to_numpy()
    assert np.max(np.abs(vals-np.array(w,float)))<2e-15
    fit=linprog(np.zeros(len(w)),A_eq=h,b_eq=h@vals,bounds=(0,None),method='highs-ds',
             options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
    assert fit.success and np.allclose(h@fit.x,np.asarray(target,dtype=float),rtol=0,atol=1e-9)
    # A change of LP solver may give another optimum. Solve the archived basis
    # exactly so that all platforms subsequently round the same design.
    keep=sorted({int(r[0])-1 for r in inputs('k7_Vertex.csv')})
    A=sp.Matrix(h[:,keep])
    rows=list(A.T.rref()[1])
    assert len(rows)==len(keep)==np.linalg.matrix_rank(h)==47
    solution=A[rows,:].inv()*sp.Matrix([target[i] for i in rows])
    v=[F(0)]*len(w)
    for j,a in zip(keep,solution):
        v[j]=F(a)
    assert min(solution)>0 and list(h@np.array(v,dtype=object))==list(target)
    same=keep==np.flatnonzero(fit.x>1e-10).tolist()
    print('LP rank 47. All 86 margins verified exactly. Solver selected the same vertex:',same)
    with (out/'branch_allocations.csv').open('w',newline='') as f:
        c=csv.writer(f)
        c.writerow(['branch_id','product_exact','vertex_exact','solver_float'])
        c.writerows([i+1,p,t,a] for i,(p,t,a) in enumerate(zip(w,v,fit.x)))
    arrays=inputs('conditional_arrays.csv')
    n=Counter()
    groups=defaultdict(list)
    for r in arrays:
        n[int(r[1])]+=int(r[2])
        groups[int(r[1])].append(r)
    # Check the common four shared settings and conditional pair balance.
    for j,group in groups.items():
        mult=[int(r[2]) for r in group]
        shared=Counter()
        for r,m in zip(group,mult):
            shared[tuple(r[3:6])]+=m
        assert len(shared)==4 and set(shared.values())=={n[j]//4}
        for i,k in combinations(range(3,len(group[0])),2):
            tab=Counter()
            for r,m in zip(group,mult):
                tab[r[i],r[k]]+=m
            assert len(tab)==len({r[i] for r in group})*len({r[k] for r in group})
            assert len(set(tab.values()))==1
    for name,br in [('Product',w),('Vertex',v)]:
        prob=[br[int(r[1])-1]*F(int(r[2]),n[int(r[1])]) for r in arrays]
        total=lcm(*(q.denominator for q in prob))
        with (SOURCE/f'k7_{name}.csv').open(newline='') as f:
            ref=csv.DictReader(f)
            keys=ref.fieldnames[:21]+['support_id']
            truth=[[row[k] for k in keys] for row in ref]
        data=[]
        for r,q in zip(arrays,prob):
            if not q:
                continue
            sid,j=r[:2]
            levels=[d[i] for d,i in zip(LEVELS,b[int(j)-1])]
            data.append([j,*labels(r)[:3],*levels,*labels(r)[3:],str(q*total),str(q),sid])
        assert data==truth, name
        with (out/f'continuous_{name}.csv').open('w',newline='') as f:
            c=csv.writer(f)
            c.writerow(keys)
            c.writerows(data)
        print(name,len(data),'weighted support points regenerated.')
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('output',type=Path)
    run(a.parse_args().output)
