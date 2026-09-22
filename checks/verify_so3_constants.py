"""Reproduce the manuscript's exact so(3) constants.

Requires SymPy. Run: python3 verify_so3_constants.py
All assertions use exact symbolic arithmetic, not numerical tolerances.
"""
from itertools import combinations
import sympy as sp

pairs = list(combinations(range(3), 2))
root2 = sp.sqrt(2)
B, F = [], []
for i, j in pairs:
    b, f = sp.zeros(3), sp.zeros(3)
    b[i, j], b[j, i] = 1 / root2, -1 / root2
    f[i, j] = f[j, i] = 1 / root2
    B.append(b)
    F.append(f)
for i in range(3):
    f = sp.zeros(3)
    f[i, i] = 1
    F.append(f)


def comm(x, y):
    return x * y - y * x


def inner(x, y):
    return sp.trace(x.T * y)


c0 = {(i, j, ell): inner(comm(B[i], B[j]), B[ell])
      for i in range(3) for j in range(3) for ell in range(3)}
coords = [(i, j, ell) for i, j in pairs for ell in range(3)]
z = sp.symbols('z0:9')
c = {}
for idx, (i, j, ell) in enumerate(coords):
    c[i, j, ell], c[j, i, ell] = z[idx], -z[idx]
for i in range(3):
    for ell in range(3):
        c[i, i, ell] = sp.S.Zero
phi = sp.Matrix([
    sum(c[1, 2, p] * c[0, p, ell]
        + c[2, 0, p] * c[1, p, ell]
        + c[0, 1, p] * c[2, p, ell] for p in range(3))
    for ell in range(3)
])
subs = {z[idx]: c0[key] for idx, key in enumerate(coords)}
D = phi.jacobian(z).subs(subs)
assert phi.subs(subs) == sp.zeros(3, 1)
assert D * D.T == sp.eye(3)
expected_D = sp.Matrix([[0, 1, 0, 0, 0, 1, 0, 0, 0],
                        [-1, 0, 0, 0, 0, 0, 0, 0, 1],
                        [0, 0, 0, -1, 0, 0, 0, -1, 0]]) / root2
assert D == expected_D

A = sp.zeros(18)
for pair_index, (i, j) in enumerate(pairs):
    for m in range(6):
        for ell in range(3):
            for q in range(6):
                val = c0[i, j, ell] * int(m == q)
                if ell == j:
                    val -= inner(comm(B[i], F[q]), F[m])
                if ell == i:
                    val -= inner(comm(F[q], B[j]), F[m])
                A[6 * pair_index + m, 6 * ell + q] = val
lam = sp.Symbol('lambda')
actual = (A.T * A).charpoly(lam).as_expr()
expected = lam**5 * (lam - sp.Rational(1, 2))**3 * (lam - 2)**3 * (lam - sp.Rational(9, 2))**7
assert sp.expand(actual - expected) == 0
assert A.rank() == 13

kappa = 1 / root2
C_alpha = 4 * 3 / kappa
C_parallel = 16 + (2 * sp.sqrt(2 * (3 - 1)) + 1) * C_alpha
assert sp.simplify(C_alpha - 12 * root2) == 0
assert sp.simplify(C_parallel - (16 + 60 * root2)) == 0
C_beta = sp.Symbol('C_beta')
C_step = sp.sqrt(3) * (C_beta + root2 * C_alpha**2 + C_alpha * C_parallel)
assert sp.simplify(C_step - sp.sqrt(3) * (C_beta + 1440 + 480 * root2)) == 0
assert min(kappa**2 / (32 * root2 * 3), kappa / (8 * 3)) == 1 / (192 * root2)
print('PASS: Jacobi Jacobian, D*D.T = I, sigma = 1')
print('PASS: exact embedding Gram characteristic polynomial')
print('PASS: embedding rank = 13, kernel dimension = 5, kappa_embed = 1/sqrt(2)')
print('PASS: propagated one-step and so(3) constants')



def exact_so21():
    d = 3
    units = []
    for i in range(d):
        for j in range(d):
            e = sp.zeros(d)
            e[i, j] = 1
            units.append(e)
    pairs = [(0, 1), (0, 2), (1, 2)]
    signs = [1, -1, -1]
    b = [(units[i*d+j] - signs[t]*units[j*d+i]) / sp.sqrt(2) for t, (i, j) in enumerate(pairs)]
    f = [(units[i*d+j] + signs[t]*units[j*d+i]) / sp.sqrt(2) for t, (i, j) in enumerate(pairs)]
    f += [units[0], units[4], units[8]]
    inner = lambda x, y: sp.trace(x.T * y)
    bracket = lambda x, y: x * y - y * x
    cc = [[inner(bracket(b[i], b[j]), z) for z in b] for i, j in pairs]
    lc = []
    for q in range(6):
        for ell in range(3):
            a = [sp.zeros(d) for _ in range(3)]
            a[ell] = f[q]
            values = []
            for fm in f:
                for ij, (i, j) in enumerate(pairs):
                    t = bracket(b[i], a[j]) + bracket(a[i], b[j])
                    t -= sum((cc[ij][l] * a[l] for l in range(3)), sp.zeros(d))
                    values.append(inner(fm, t))
            lc.append(sp.Matrix(values))
    L = sp.Matrix.hstack(*lc)
    D = sp.Matrix.hstack(*[sp.Matrix([
        inner(fm, bracket(z, bi)) for fm in f for bi in b]) for z in units])
    eig_l = (L.T * L).eigenvals()
    eig_d = (D.T * D).eigenvals()
    assert L * D == sp.zeros(18, 9)
    assert L.rank() == 13 and D.rank() == 5
    t = sp.Symbol("t")
    char_l = sp.factor((L.T*L).charpoly(t).as_expr())
    char_d = sp.factor((D.T*D).charpoly(t).as_expr())
    assert sp.expand(char_l-t**5*(t-sp.Rational(1,2))**3*(t-2)**3*(t-sp.Rational(9,2))**7)==0
    assert sp.expand(char_d-t**4*(t-3)**5)==0
    J = sp.diag(1,1,-1)
    assert all(x.T*J+J*x == sp.zeros(3) for x in b)
    assert sp.Matrix([[inner(x,y) for y in b] for x in b]) == sp.eye(3)
    assert sp.Matrix([[inner(x,y) for y in b+f] for x in b+f]) == sp.eye(9)
    assert all(bracket(x,y)==sum((inner(bracket(x,y),z)*z for z in b),sp.zeros(3)) for x in b for y in b)
    adjoints = [sp.Matrix.hstack(*[sp.Matrix([inner(z,bracket(x,y)) for z in b]) for y in b]) for x in b]
    killing = sp.Matrix([[sp.trace(x*y) for y in adjoints] for x in adjoints])
    assert killing.det()!=0
    assert any(e<0 for e in killing.eigenvals()) and any(e>0 for e in killing.eigenvals())
    a = sp.Symbol("a", positive=True)
    central = sp.eye(3)/sp.sqrt(3)
    perturbed = [(b[0]+a*central)/sp.sqrt(1+a*a), b[1], b[2]]
    residuals=[]
    for i,j in pairs:
        c=bracket(perturbed[i],perturbed[j])
        residuals.append(sp.simplify(c-sum((inner(c,z)*z for z in perturbed),sp.zeros(3))))
    residual_gram=sp.simplify(sp.Matrix([[inner(x,y) for y in residuals] for x in residuals]))
    assert sp.simplify(residual_gram - sp.diag(0,0,a*a/(2*(1+a*a)))) == sp.zeros(3)
    return {"L_transpose_L_spectrum": {str(k): v for k, v in eig_l.items()},
            "D_transpose_D_spectrum": {str(k): v for k, v in eig_d.items()},
            "L_characteristic_polynomial": str(char_l),
            "D_characteristic_polynomial": str(char_d),
            "killing_form": str(killing),
            "kappa": "1/sqrt(2)", "tau": "sqrt(3)",
            "radius_from_existing_theorem": "1/(1152*sqrt(6))",
            "constant_from_existing_theorem": "2*sqrt(6)",
            "L_D_zero": True, "kernel_equals_conjugations": True,
            "orthonormality_and_exact_closure": True,
            "central_graph_residual_gram": str(residual_gram),
            "scope": "Exact evaluation of an additional reference for the existing theorem; not a new general proof audit."}


def exact_rigidity_and_constants():
    A=sp.Matrix(3,3,sp.symbols('a11 a12 a13 a21 a22 a23 a31 a32 a33'))
    e=[sp.eye(3)[:,i] for i in range(3)]
    mu=lambda x,y:A*x.cross(y)
    jac=sum((mu(e[i],mu(e[j],e[k])) for i,j,k in
             [(0,1,2),(1,2,0),(2,0,1)]),sp.zeros(3,1))
    w=sp.Matrix([A[2,1]-A[1,2],A[0,2]-A[2,0],A[1,0]-A[0,1]])
    assert sp.simplify(jac-A*w)==sp.zeros(3,1)
    g=sp.Matrix(3,3,sp.symbols('g11 g12 g13 g21 g22 g23 g31 g32 g33'))
    x=sp.Matrix(sp.symbols('x1:4')); y=sp.Matrix(sp.symbols('y1:4'))
    assert sp.simplify((g*x).cross(g*y)-g.adjugate().T*x.cross(y))==sp.zeros(3,1)
    t=1/sp.sqrt(2); A0=-t*sp.eye(3); boundary=sp.diag(-t,-t,0)
    units=[]
    for i in range(3):
        for j in range(3):
            unit=sp.zeros(3);unit[i,j]=1;units.append(unit)
    b=[(units[3*i+j]-units[3*j+i])/sp.sqrt(2) for i,j in [(0,1),(0,2),(1,2)]]
    inner=lambda x,y:sp.trace(x.T*y)
    bracket=lambda x,y:x*y-y*x
    reference=sp.Matrix.hstack(*[sp.Matrix([inner(z,bracket(b[i],b[j])) for z in b])
                               for i,j in [(1,2),(2,0),(0,1)]])
    assert reference==A0
    h=sp.symbols('h',positive=True)
    frame=[(b[0]+h*sp.eye(3)/sp.sqrt(3))/sp.sqrt(1+h*h),b[1],b[2]]
    normal=[]
    for i,j in [(0,1),(0,2),(1,2)]:
        value=bracket(frame[i],frame[j])
        normal.append(sp.simplify(value-sum((inner(value,z)*z for z in frame),sp.zeros(3))))
    compact_gram=sp.simplify(sp.Matrix([[inner(x,y) for y in normal] for x in normal]))
    assert sp.simplify(compact_gram-sp.diag(0,0,h*h/(2*(1+h*h))))==sp.zeros(3)
    assert boundary.rank()==2 and A0.rank()==3
    assert (boundary-A0).T*(boundary-A0)==sp.diag(0,0,sp.Rational(1,2))
    assert w.subs(dict(zip(A,boundary)))==sp.zeros(3,1)
    m1,m2,m3=sp.symbols('m1 m2 m3',positive=True)
    M=sp.diag(m1,m2,m3)
    gg=sp.diag(sp.sqrt(m1),sp.sqrt(m2),sp.sqrt(m3))/sp.sqrt(M.det())
    assert sp.simplify(gg*A0*gg.T/gg.det()+t*M)==sp.zeros(3)
    # The proof extends this diagonal identity by orthogonal diagonalization.
    k=3; sig=1; ke=t; C1=16; CG=4*k/ke
    rho0=min(sp.Rational(1,48),t/3)
    rho1=min(rho0/2,ke/8)
    Lc=18; rstar=ke/(48*sp.sqrt(6))
    r1=min(rstar,rho1/Lc)
    fixed_term=sp.simplify(r1/(4*CG))
    assert rho0==sp.Rational(1,48)
    assert rho1==sp.Rational(1,96)
    assert sp.simplify(r1-sp.Rational(1,1728))==0
    assert sp.simplify(fixed_term-1/(82944*sp.sqrt(2)))==0
    assert fixed_term<1/(192*sp.sqrt(2))
    assert fixed_term<ke/(8*C1)
    cb=sp.symbols('C_beta',nonnegative=True)
    cstep=sp.sqrt(3)*(cb+1440+480*sp.sqrt(2))
    cross=sp.solve(sp.Eq(1/(2*cstep),fixed_term),cb)[0]
    assert sp.simplify(1/(2*cstep.subs(cb,cross))-fixed_term)==0
    ratio=sp.simplify((1/(1152*sp.sqrt(6)))/(r1/2))
    assert sp.simplify(ratio-sp.sqrt(sp.Rational(3,2)))==0
    return {
      'jacobi_polynomial_identity':True,
      'reference_matrix_matches_normalized_so3_basis':True,
      'compact_central_graph_residual_gram':str(compact_gram),
      'general_cross_product_covariance':True,
      'positive_definite_orbit_construction_diagonal_check':True,
      'boundary_bracket_rank':2,
      'squared_boundary_distance':'1/2',
      'kappa_bracket':'1/sqrt(2)',
      'rho0':str(rho0),'rho1':str(rho1),
      'r1':str(r1),'r1_decimal':float(r1),
      'fixed_epsilon_term':str(fixed_term),'fixed_epsilon_decimal':float(fixed_term),
      'C_beta_crossover':str(cross),'C_beta_crossover_decimal':float(cross),
      'reference_radius_ratio':str(ratio),
      'scope':'Exact identities supplement the analytic proof; no assertion that B.3 holds.'
    }



# Conjugation operator in the same input-coordinate order as A above.
units=[]
for i in range(3):
    for j in range(3):
        unit=sp.zeros(3); unit[i,j]=1; units.append(unit)
conjugation=sp.Matrix.hstack(*[sp.Matrix([
    inner(f,comm(unit,b)) for b in B for f in F]) for unit in units])
assert A*conjugation==sp.zeros(18,9)
assert sp.expand((conjugation.T*conjugation).charpoly(lam).as_expr()
                 -lam**4*(lam-3)**5)==0

noncompact=exact_so21()
propagated=exact_rigidity_and_constants()
assert noncompact['killing_form']=='Matrix([[-1, 0, 0], [0, 1, 0], [0, 0, 1]])'
rho0=sp.Rational(1,48); rho1=sp.Rational(1,96); Lc=18
r1=sp.Rational(1,1728); eps0=1/(82944*sp.sqrt(2))
cb=244*sp.sqrt(2)
cstep=sp.sqrt(3)*(1440+724*sp.sqrt(2))
assert r1==min(1/(48*sp.sqrt(12)),rho1/Lc)
assert sp.simplify(min(1/(192*sp.sqrt(2)),kappa/(8*16),
                       1/(2*cstep),r1/(4*C_alpha))-eps0)==0
assert sp.simplify((1/(1152*sp.sqrt(6)))/(r1/2)-sp.sqrt(sp.Rational(3,2)))==0


def classical_scalar_checks():
    """Exact finite checks supplement the all-dimension proofs in Appendix D."""
    for d in range(2,5):
        e=[]
        for i in range(d):
            for j in range(d):
                u=sp.zeros(d); u[i,j]=1; e.append(u)
        sl=[e[i*d+j] for i in range(d) for j in range(d) if i!=j]
        for q in range(1,d):
            h=sp.zeros(d)
            for i in range(q): h[i,i]=1
            h[q,q]=-q
            sl.append(h/sp.sqrt(q*(q+1)))
        bracket_map=sp.Matrix.hstack(*[sp.Matrix([
            inner(v,comm(x,y)) for v in sl])
            for i,x in enumerate(sl) for y in sl[i+1:]])
        assert sp.simplify(bracket_map*bracket_map.T-d*sp.eye(d*d-1))==sp.zeros(d*d-1)
    for d in range(3,7):
        so=[]
        for i,j in combinations(range(d),2):
            x=sp.zeros(d); x[i,j]=1/sp.sqrt(2); x[j,i]=-1/sp.sqrt(2); so.append(x)
        rayleigh=sum(inner(so[0],comm(x,y))**2 for i,x in enumerate(so) for y in so[i+1:])
        assert sp.simplify(rayleigh-sp.Rational(d-2,2))==0
    for m in range(1,4):
        omega=sp.zeros(2*m)
        for i in range(m): omega[i,m+i]=1; omega[m+i,i]=-1
        matrices=[]
        for i in range(m):
            for j in range(m):
                x=sp.zeros(2*m); x[i,j]=1/sp.sqrt(2); x[m+j,m+i]=-1/sp.sqrt(2)
                matrices.append(x)
        for i in range(m):
            for j in range(i,m):
                for upper in [True,False]:
                    x=sp.zeros(2*m)
                    if upper:
                        x[i,m+j]=1 if i==j else 1/sp.sqrt(2)
                        x[j,m+i]=1 if i==j else 1/sp.sqrt(2)
                    else:
                        x[m+i,j]=1 if i==j else 1/sp.sqrt(2)
                        x[m+j,i]=1 if i==j else 1/sp.sqrt(2)
                    matrices.append(x)
        v=omega/sp.sqrt(2*m)
        assert all(x.T*omega+omega*x==sp.zeros(2*m) for x in matrices)
        rayleigh=sum(inner(v,comm(x,y))**2 for i,x in enumerate(matrices) for y in matrices[i+1:])
        assert sp.simplify(rayleigh-(m+1))==0
    return {'sl_dimensions':[2,3,4], 'so_dimensions':[3,4,5,6], 'sp_dimensions':[2,4,6]}


scalar=classical_scalar_checks()
for f in F:
    for x in B:
        for y in B:
            assert inner(comm(f,x),y)==0
            assert inner(comm(x,y),f)==0
print('PASS: exact compact and noncompact conjugation spectra and central perturbation families')
print('PASS: three-dimensional bracket identities and boundary example')
print('PASS: rho0 = 1/48, rho1 = 1/96, Lc = 18, r1 = 1/1728')
print('PASS: epsilon0 = 1/(82944*sqrt(2)); direct-radius ratio = sqrt(3/2)')
print('PASS: scalar-cochain spectral identities in the checked dimensions')
print('PASS: first-variation cancellation at the standard so(3) reference')
print('These exact checks supplement the proofs; they do not prove general neighborhood compatibility.')

import sympy as s

def exact_reference():
    units=[]
    for i in range(3):
        for j in range(3):
            v=s.zeros(3);v[i,j]=1;units.append(v)
    B=[(units[3*i+j]-units[3*j+i])/s.sqrt(2) for i,j in pairs]
    F=[(units[3*i+j]+units[3*j+i])/s.sqrt(2) for i,j in pairs]
    F += [units[0],units[4],units[8]]
    ip=lambda a,b:s.trace(a.T*b)
    comm=lambda a,b:a*b-b*a
    c=s.Matrix([[ip(comm(B[i],B[j]),v) for v in B] for i,j in pairs])
    G=[s.Matrix([[ip(comm(v,fq),fm) for fq in F] for fm in F]) for v in B]
    A=s.zeros(18)
    for ij,(i,j) in enumerate(pairs):
        for l in range(3):
            block=c[ij,l]*s.eye(6)
            if l==j:block-=G[i]
            if l==i:block+=G[j]
            A[6*ij:6*(ij+1),6*l:6*(l+1)]=block
    D=s.Matrix.hstack(G[2],-G[1],G[0])
    assert D*A==s.zeros(6,18)
    scalar=s.Matrix([0,0,0,1,1,1])/s.sqrt(3)
    assert D*D.T==3*(s.eye(6)-scalar*scalar.T)
    assert A.rank()==13 and D.rank()==5
    assert (A.T*A).eigenvals()=={s.S.Zero:5,s.Rational(1,2):3,s.Integer(2):3,s.Rational(9,2):7}
    # Verify the source-dependent algebraic cancellation with general symmetric coefficients.
    aa,bb,cc,dd,ee,ff=s.symbols('a b c d e f')
    M=s.Matrix([[aa,dd,ee],[dd,bb,ff],[ee,ff,cc]])
    source=s.Matrix.vstack(M[:,2].T,-M[:,1].T,M[:,0].T)
    # Three general 2-by-2 matrices suffice to check the noncommutative block formula.
    T=[s.Matrix(2,2,[s.Symbol(f'g{i}_{j}') for j in range(4)]) for i in range(3)]
    At=s.zeros(6)
    for ij,(i,j) in enumerate(pairs):
        for l in range(3):
            block=source[ij,l]*s.eye(2)
            if l==j:block-=T[i]
            if l==i:block+=T[j]
            At[2*ij:2*(ij+1),2*l:2*(l+1)]=block
    Dt=s.Matrix.hstack(T[2],-T[1],T[0])
    curvature=[]
    for ij,(i,j) in enumerate(pairs):
        curvature.append(T[i]*T[j]-T[j]*T[i]-sum((source[ij,l]*T[l] for l in range(3)),s.zeros(2)))
    assert s.simplify(Dt*At-s.Matrix.hstack(-curvature[2],curvature[1],-curvature[0]))==s.zeros(2,6)
    rstar=1/(48*s.sqrt(12));frame=s.sqrt(6)*rstar
    perturb=s.simplify(s.sqrt(3)*6*frame)
    coercivity=s.Rational(3,2)-perturb
    assert s.simplify(perturb-s.sqrt(6)/16)==0 and coercivity>1
    C1=16;calpha=2*s.sqrt(6)
    cb=s.simplify(s.sqrt(2)*C1+calpha*(6+2*C1)*s.sqrt(3))
    assert cb==244*s.sqrt(2)
    cstep=s.simplify(s.sqrt(3)*(cb+1440+480*s.sqrt(2)))
    epsilon=s.Min(1/(82944*s.sqrt(2)),1/(2*cstep))
    assert epsilon==1/(82944*s.sqrt(2))
    return B,F,{'D0_A0_zero':True,'D0_D0_star':'3*(I-u*u.T), u=(0,0,0,1,1,1)/sqrt(3)',
     'rank_A0':13,'rank_D0':5,'curvature_composition_identity':True,
     'D_perturbation_bound':str(perturb),'range_complement_coercivity':str(coercivity),
     'C_beta':str(cb),'C_beta_decimal':float(cb),'C_step':str(cstep),'epsilon0':str(epsilon)}


def exact_sl2():
    E12=s.Matrix([[0,1],[0,0]]);E21=E12.T
    B=[(E12-E21)/s.sqrt(2),(E12+E21)/s.sqrt(2),s.diag(1,-1)/s.sqrt(2)]
    F=s.eye(2)/s.sqrt(2)
    comm=lambda X,Y:X*Y-Y*X
    ip=lambda X,Y:s.trace(X.T*Y)
    A0=s.Matrix([[ip(comm(B[i],B[j]),b) for b in B] for i,j in pairs])
    assert all(ip(comm(b,F),F)==0 for b in B)
    assert A0.T*A0==2*s.eye(3) and A0.rank()==3
    return {'reference_gram':'2*I3','rank_A0':3,'E0_dimension':3,'codomain_dimension':3,
            'kappa_embed':'sqrt(2)','compatibility':'Surjectivity under Lemma B.2; any positive C_beta is admissible'}


_, _, compatibility_identities = exact_reference()
sl2_identity = exact_sl2()
print("PASS: exact compatibility identities, C_beta and the sl(2) reference")
