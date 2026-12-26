"""Generate [SIM] training data: KWN chain states over the prior box (Latin hypercube).
Inputs (8): logD720, Q, sigma, feq720, Tsolv, logN0, x0, dT.
Outputs: for the six withdrawal points (720/4, 720/8, +620/1, /2, /4, /8):
f (volume fraction), r (number-mean radius, m), Nv (m^-3)."""
import sys, time, numpy as np
from multiprocessing import Pool
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kwn

BOX = np.array([[-20.5, -17.5],   # logD720 (m2/s)  widened in Stage 1 (JMRT 2023 sizes need faster kinetics) [ASSUMPTION, wide]
                [150., 280.],     # Q (kJ/mol)  JMRT 2023 apparent 157-160; bulk Nb higher  [LIT-informed]
                [0.06, 0.14],     # sigma (J/m2), Kermanpur 2022 best 0.125 (TC-PRISMA, disc)  [LIT-informed]
                [0.10, 0.25],     # feq720 lumped gamma''+gamma'; Drexler 2018 APT fully aged sum 0.23  [LIT-informed]
                [880., 940.],     # gamma'' solvus (C)  [ASSUMPTION]
                [20., 27.],       # log10 effective nucleation sites (m^-3); Kermanpur 6.1e20  [LIT-informed]
                [0.045, 0.056],   # x0 lumped Nb+Ti+Al in solution (spec range, less NbC)  [LIT spec]
                [-30., 30.]])     # ageing temperature offset (K)  [ASSUMPTION]
NAMES = ['logD720', 'Q', 'sigma', 'feq720', 'Tsolv', 'logN0', 'x0', 'dT']


MODE = 'chain'


def one(v):
    th = dict(zip(NAMES[:7], v[:7]))
    p = kwn.derived(th)
    t = time.time()
    z = kwn.chain_states(p, dT=v[7], nb=150) if MODE == 'chain' else kwn.iso_states(p, v[7], nb=150)
    return np.concatenate([z[:, 0], z[:, 1], z[:, 2], [time.time() - t]])


def lhs(n, seed):
    rng = np.random.default_rng(seed)
    u = (rng.permuted(np.tile(np.arange(n), (8, 1)), axis=1).T + rng.random((n, 8))) / n
    return BOX[:, 0] + u * (BOX[:, 1] - BOX[:, 0])


if __name__ == '__main__':
    n, seed, out, nproc = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    if len(sys.argv) > 5 and sys.argv[5] == 'iso':
        MODE = 'iso'
        BOX[7] = [690., 860.]     # isothermal temperature (C) for JMRT 2023 conditions
        NAMES[7] = 'T_C'
    X = lhs(n, seed)
    kwn.chain_states(kwn.derived(dict(zip(NAMES[:7], X[0, :7]))))  # compile
    with Pool(nproc) as pool:
        Y = np.array(pool.map(one, X, chunksize=2))
    np.savez(out, X=X, Y=Y, names=NAMES, box=BOX)
    print('done', n, 'mean s/run', Y[:, -1].mean(), 'max', Y[:, -1].max())
