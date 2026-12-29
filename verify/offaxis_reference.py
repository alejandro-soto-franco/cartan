"""Exact 1D symmetry reduction of the periodic, site-weighted outgoing-edge graph."""
from fractions import Fraction as F
import json

def eliminate(mat, n):
    # Exact rational Gaussian elimination, with a pinned gauge.
    for j in range(n+3): mat[0][j]=F(j==0)
    for j in range(n):
        pivot=next(i for i in range(j,n) if mat[i][j])
        mat[j],mat[pivot]=mat[pivot],mat[j]
        v=mat[j][j]; mat[j]=[x/v for x in mat[j]]
        for i in range(n):
            if i==j or not mat[i][j]: continue
            v=mat[i][j]
            mat[i]=[a-v*b for a,b in zip(mat[i],mat[j])]

def solve_full(n, shifts, translation=0):
    # Direct 3D node/edge assembly; no reduction to the phase coordinate.
    nodes=[(i,j,k) for k in range(n) for j in range(n) for i in range(n)]
    index={x:i for i,x in enumerate(nodes)}
    count=len(nodes)
    weights=[F(1 if (sum(a*b for a,b in zip(x,shifts))+translation)%n<n//2 else 4) for x in nodes]
    matrix=[[F(0) for _ in range(count+3)] for _ in nodes]
    edges=[]
    for t,x in enumerate(nodes):
        for axis in range(3):
            y=list(x); y[axis]=(y[axis]+1)%n; h=index[tuple(y)]
            w=weights[t]
            matrix[t][t]+=w; matrix[h][h]+=w
            matrix[t][h]-=w; matrix[h][t]-=w
            matrix[t][count+axis]+=w; matrix[h][count+axis]-=w
            edges.append((t,h,axis,w))
    eliminate(matrix,count)
    result=[[F(0) for _ in range(3)] for _ in range(3)]
    balance=[[F(0) for _ in range(3)] for _ in nodes]
    for t,h,axis,w in edges:
        for b in range(3):
            flux=w*(F(axis==b)+matrix[h][count+b]-matrix[t][count+b])
            result[axis][b]+=flux/count
            balance[t][b]-=flux
            balance[h][b]+=flux
    assert all(v==0 for row in balance for v in row)
    return result

def solve(n, shifts, translation=0):
    k=[F(1 if (i+translation)%n<n//2 else 4) for i in range(n)]
    # Pin u(0)=0. Assemble graph L = G^T K G and RHS -G^T K e_b.
    mat=[[F(0) for _ in range(n+3)] for _ in range(n)]
    for t in range(n):
        for axis,s in enumerate(shifts):
            h=(t+s)%n
            mat[t][t]+=k[t];mat[h][h]+=k[t]
            mat[t][h]-=k[t];mat[h][t]-=k[t]
            mat[t][n+axis]+=k[t]; mat[h][n+axis]-=k[t]
    eliminate(mat,n)
    effective=[[F(0) for _ in range(3)] for _ in range(3)]
    for a,s in enumerate(shifts):
        for b in range(3):
            effective[a][b]=sum(k[t]*(F(a==b)+mat[(t+s)%n][n+b]-mat[t][n+b]) for t in range(n))/n
    assert all(effective[i][j]==effective[j][i] for i in range(3) for j in range(3))
    return effective

def matrix(rows, denominator=1):
    return [[F(v,denominator) for v in row] for row in rows]

a4=[[F(91,40),F(-9,40),F(-9,40)],[F(-9,40),F(91,40),F(-9,40)],[F(-9,40),F(-9,40),F(3281,1640)]]
a5=matrix([[21937,-1989,-2169],[-1989,21937,-2169],[-2169,-2169,19264]],8545)
plus=[[F(41,20),F(-9,20),F(0)],[F(-9,20),F(41,20),F(0)],[F(0),F(0),F(5,2)]]
reflected=[[F(3281,1640),F(81,1640),F(0)],[F(81,1640),F(3281,1640),F(0)],[F(0),F(0),F(5,2)]]
cases=[(4,(1,1,2),0,a4),(5,(1,1,2),0,a5),(5,(1,1,2),2,a5),(5,(2,1,1),0,[[a5[(i+2)%3][(j+2)%3] for j in range(3)] for i in range(3)]),(4,(1,1,0),0,plus),(4,(1,-1,0),0,reflected)]
for n,s,t,want in cases:
    assert solve(n,s,t)==want
    assert solve_full(n,s,t)==want
for n in range(4,65,2):
    m=solve(n,(1,-1,0))
    assert m[0][0]+m[0][1]==F(5,2)-F(9,5*n)
    assert m[0][0]-m[0][1]==F(8,5)/(1-F(18,25*n))
print(json.dumps({'scope':'exact discrete graph (not continuum)','cases':[{'n':n,'shift':s,'translation':t,'tensor':[[str(v) for v in row] for row in m]} for n,s,t,m in cases],'full_graph_checks':6,'mirror_even_grid_checks':31},indent=2))
