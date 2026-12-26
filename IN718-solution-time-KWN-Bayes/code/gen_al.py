"""Refinement round: [SIM] KWN runs (a) targeted near the joint posterior (active learning)
and (b) fresh Latin hypercube over a widened prior box.  Usage:
  python gen_al.py chain|iso n_target n_lhs out.npz nproc posterior1.npz [posterior2.npz ...]"""
import sys, glob, numpy as np
from multiprocessing import Pool
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_training as G

# widened box (Stage 1 posterior sat on Q, Tsolv, logN0_DA and dT_B edges)
WIDE = np.array([[-20.5, -17.5], [110., 280.], [0.04, 0.16], [0.10, 0.25], [880., 1000.],
                 [17., 27.], [0.040, 0.058], [-45., 45.]])
ISO_T = [680., 870.]


def posterior_rows(files, mode):
    rows = []
    for f in files:
        d = np.load(f)
        S, n = d['samples'], list(d['names'])
        g = lambda k: S[:, n.index(k)] if k in n else np.zeros(len(S))
        base = np.column_stack([g('logD720'), g('Q'), g('sigma'), g('feq720'), g('Tsolv')])
        if mode == 'chain':
            for lN, x0, dT in [(g('logN0'), g('x0') * (1 + g('a1')), 0 * g('x0')),
                               (g('logN0'), g('x0') * (1 - g('a1')), 0 * g('x0')),
                               (g('logN0') + g('dlogN'), g('x0') + g('dx0'), 0 * g('x0')),
                               (g('logN0') + g('dlogN'), g('x0') + g('dx0'), g('dT_B')),
                               (g('logN0_W'), g('x0_W'), 0 * g('x0'))]:
                rows.append(np.column_stack([base, lN, x0, dT]))
        else:
            for T in (700., 750., 800., 850.):
                rows.append(np.column_stack([base, g('logN0_DA'), g('x0_DA'), np.full(len(S), T)]))
    return np.vstack(rows)


if __name__ == '__main__':
    mode, nt, nl, out, nproc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5])
    files = sys.argv[6:]
    box = WIDE.copy()
    if mode == 'iso':
        box[7] = ISO_T
        G.MODE = 'iso'
        G.NAMES[7] = 'T_C'
    rng = np.random.default_rng(42)
    P = posterior_rows(files, mode)
    sd = P.std(0) + 1e-9 * (box[:, 1] - box[:, 0])
    pick = P[rng.choice(len(P), nt)]
    Xt = pick + rng.normal(0, 1, pick.shape) * 0.5 * sd          # jitter around the posterior
    if mode == 'iso':
        Xt[:, 7] = pick[:, 7] + rng.normal(0, 15, nt)
    Xt = np.clip(Xt, box[:, 0], box[:, 1])
    G.BOX = box
    Xl = G.lhs(nl, 43)
    X = np.vstack([Xt, Xl])
    with Pool(nproc) as pool:
        Y = np.array(pool.map(G.one, X, chunksize=2))
    np.savez(out, X=X, Y=Y, names=G.NAMES, box=box, n_target=nt)
    print('done', mode, len(X), 'mean s', Y[:, -1].mean(), 'max', Y[:, -1].max())
