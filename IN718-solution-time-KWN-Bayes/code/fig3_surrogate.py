"""Fig. 3: chain-surrogate accuracy against direct KWN on fresh runs (not used in training), drawn from the
final validity-bound posteriors (g1_, g2_) of null, M0, M1, M2. Hardness via strength_HV with each draw's K, r_c."""
import sys, pickle, numpy as np
from multiprocessing import Pool
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kwn, infer5

EC = pickle.load(open('../runs/ens_chain5.pkl', 'rb')); EI = pickle.load(open('../runs/ens_iso3.pkl', 'rb'))
KEYS = ['logD720', 'Q', 'sigma', 'feq720', 'Tsolv', 'logN0', 'x0']


def rows(m, n, rng):
    S = np.vstack([np.load(f'../runs/g{s}_{m}.npz')['samples'] for s in (1, 2)])
    M = infer5.Joint5(m, EC, EI)
    out = []
    for t in S[rng.choice(len(S), n, replace=False)]:
        g = lambda k: M.get(t, k)
        b = [g(k) for k in KEYS[:5]]
        for lN, x0, dT in [(g('logN0'), g('x0'), 0.0), (g('logN0') + g('dlogN'), g('x0') + g('dx0'), g('dT_B'))]:
            out.append((b + [lN, x0, dT], g('K'), g('rc_nm') * 1e-9, m))
    return out


def run(r):
    x = r[0]
    z = kwn.chain_states(kwn.derived(dict(zip(KEYS, x[:7]))), dT=x[7])
    return z[:, 0], z[:, 1]


if __name__ == '__main__':
    rng = np.random.default_rng(5)
    R = sum([rows(m, 40, rng) for m in ['Mnull', 'M0', 'M1', 'M2']], [])
    with Pool(4) as p:
        Z = p.map(run, R)
    X = np.clip(np.array([r[0] for r in R]), EC.box[:, 0], EC.box[:, 1])
    f, r = EC.states(X)
    K = np.array([r_[1] for r_ in R]); rc = np.array([r_[2] for r_ in R])
    hs = np.array([kwn.strength_HV(f[i], r[i], K[i], rc[i]) for i in range(len(R))])
    hk = np.array([kwn.strength_HV(Z[i][0], Z[i][1], K[i], rc[i]) for i in range(len(R))])
    rk = np.array([Z[i][1] for i in range(len(R))])
    np.savez('../figures/fig3_data.npz', hs=hs, hk=hk, rs=r, rk=rk,
             model=np.array([r_[3] for r_ in R]))
    e = hs - hk
    print('n', len(R), 'HV RMSE all', np.sqrt((e ** 2).mean()).round(2), 'median abs', np.median(np.abs(e)).round(2),
          'per step', np.sqrt((e ** 2).mean(0)).round(1))
