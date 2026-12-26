"""Does the 720 -> 620 C furnace cool (55 C/h, user 24 Dec 2026) matter? Direct KWN on posterior draws with the
isothermal chain used so far vs a chain with the ramp inserted (10 steps of 10 C, 10/55 h each) between the 720 C/8 h
withdrawal and the start of the 620 C hold. Assumes the stated 620 C hold times start once 620 C is reached."""
import sys, numpy as np
from multiprocessing import Pool
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kwn

KEYS = ['logD720', 'Q', 'sigma', 'feq720', 'Tsolv', 'logN0', 'x0']


def chain_ramp(p, dT=0.0, nb=300, rate=55.0):
    T1, T2 = 720 + 273.15 + dT, 620 + 273.15 + dT
    ramp_T = T1 - (np.arange(10) + 0.5) * (T1 - T2) / 10
    temps = np.concatenate([[T1, T1], ramp_T, [T2, T2, T2, T2]])
    durs = np.concatenate([[4, 4], np.full(10, (T1 - T2) / rate / 10), [1, 1, 2, 4]]) * 3600.0
    z = kwn.run_segments(p['x0'], temps, durs, p['D720'], p['Q'] * 1e3, p['sigma'], p['xeq720'], p['H'],
                         p['N0'], 0.4, 0.01, nb)
    return z[[0, 1, 12, 13, 14, 15]]


def run(a):
    x, K, rc = a
    p = kwn.derived(dict(zip(KEYS, x[:7])))
    z0 = kwn.chain_states(p, dT=x[7]); z1 = chain_ramp(p, dT=x[7])
    h0 = kwn.strength_HV(z0[:, 0], z0[:, 1], K, rc); h1 = kwn.strength_HV(z1[:, 0], z1[:, 1], K, rc)
    return h1 - h0, z0[:, 1], z1[:, 1], z0[:, 0], z1[:, 0]


if __name__ == '__main__':
    rng = np.random.default_rng(1)
    rows = []
    for m in ['M0', 'M2']:
        d = np.load(f'../runs/g1_{m}.npz'); S, n = d['samples'], list(d['names'])
        g = lambda t, k: t[n.index(k)] if k in n else 0.0
        for t in S[rng.choice(len(S), int(sys.argv[1]), replace=False)]:
            b = [g(t, k) for k in KEYS[:5]]
            rows.append((np.array(b + [g(t, 'logN0'), g(t, 'x0'), 0.0]), g(t, 'K'), g(t, 'rc_nm') * 1e-9))
            rows.append((np.array(b + [g(t, 'logN0') + g(t, 'dlogN'), g(t, 'x0') + g(t, 'dx0'), g(t, 'dT_B')]), g(t, 'K'), g(t, 'rc_nm') * 1e-9))
    with Pool(int(sys.argv[2])) as p:
        R = p.map(run, rows)
    dh = np.array([r[0] for r in R])
    print('HV(ramp) - HV(isothermal) per stage [720/4, 720/8, 620/1, 620/2, 620/4, 620/8]')
    print(' median', np.median(dh, 0).round(1)); print(' 5%', np.percentile(dh, 5, 0).round(1)); print(' 95%', np.percentile(dh, 95, 0).round(1))
    rr = np.array([r[2] / r[1] for r in R]); ff = np.array([r[4] - r[3] for r in R])
    print(' radius ratio median', np.median(rr, 0).round(3), ' df median', np.median(ff, 0).round(4))
    np.save('../results/ramp_test_dHV.npy', dh)
