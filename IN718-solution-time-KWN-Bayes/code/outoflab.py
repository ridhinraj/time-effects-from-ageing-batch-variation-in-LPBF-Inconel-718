"""Out-of-lab check against Tucho & Hansen 2021 (Metals 11:266, doi 10.3390/met11020266, Table 3) [LIT]:
L-PBF IN718, solution 1100 C for 1 h or 3 h + WQ, aged 760 C/10 h + 650 C/10 h; HV5.
   solution-treated: 249 (1 h), 200 (3 h); aged: 456 +- 4 (1 h), 444 +- 5 (3 h).
For each mechanism, posterior draws (final validity-bound fit, our lab) are run through DIRECT KWN with their
ageing schedule, for the 1 h state and the 3 h state (3 h = our route change dlogN / dx0 / a1-free; M0 = none,
because a furnace offset in our batch B says nothing about their furnace). Prediction = precipitation-hardening
difference dP = dHV_p(3 h) - dHV_p(1 h).
TRANSFER ASSUMPTION (stated, untested): the 1 h -> 3 h change in sites/solute learned at 1200 C applies at 1100 C.
Two readings of their data, because the strengthening contributions need not add:
   (i) additive: dP_obs = (444 - 200) - (456 - 249) = +37 HV (matrix softening carried into the aged state);
   (ii) matrix recovers fully in ageing: dP_obs = 444 - 456 = -12 HV.
usage: outoflab.py chain_pkl iso_pkl out_json models"""
import sys, json, pickle, numpy as np
from multiprocessing import Pool
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kwn, infer5

EC, EI = pickle.load(open(sys.argv[1], 'rb')), pickle.load(open(sys.argv[2], 'rb'))
NAMES = {}


def run(args):
    m, t = args
    M = infer5.Joint5(m, EC, EI)
    g = lambda k: M.get(t, k)
    base = dict(logD720=g('logD720'), Q=g('Q'), sigma=g('sigma'), feq720=g('feq720'), Tsolv=g('Tsolv'))
    out = []
    for lN, x0 in [(g('logN0'), g('x0')), (g('logN0') + g('dlogN'), g('x0') + g('dx0'))]:
        p = kwn.derived(dict(base, logN0=lN, x0=x0))
        z = kwn.run_segments(p['x0'], np.array([760 + 273.15, 650 + 273.15]), np.array([10, 10]) * 3600.0,
                             p['D720'], p['Q'] * 1e3, p['sigma'], p['xeq720'], p['H'], p['N0'], 0.4, 0.01, 300)
        out.append(kwn.strength_HV(z[-1:, 0], z[-1:, 1], g('K'), g('rc_nm') * 1e-9)[0])
    return out[1] - out[0], g('sigc')


if __name__ == '__main__':
    rng = np.random.default_rng(11)
    res = {}
    for m in sys.argv[4].split(','):   # Mnull and M0 have dP = 0 by construction
        S = np.vstack([np.load(f'../runs/g{s}_{m}.npz')['samples'] for s in (1, 2)])
        D = S[rng.choice(len(S), 120, replace=False)]
        with Pool(4) as pool:
            o = np.array(pool.map(run, [(m, t) for t in D]))
        dP = o[:, 0]
        # observation noise for a difference of two coupon means: their SDs (4, 5 HV) plus our coupon scatter
        # is NOT added (their values are means over a coupon); a 10 HV model-transfer allowance is added.
        sd = np.sqrt(4 ** 2 + 5 ** 2 + 10 ** 2)
        sc = {}
        for lab_, y in [('additive_+37', 37.0), ('recovered_-12', -12.0)]:
            lp = -0.5 * ((y - dP) / sd) ** 2 - np.log(sd * np.sqrt(2 * np.pi))
            sc[lab_] = float(np.log(np.mean(np.exp(lp - lp.max()))) + lp.max())
        res[m] = dict(dP=np.percentile(dP, [5, 25, 50, 75, 95]).tolist(), score=sc, n=len(dP))
        print(m, 'dP 5/50/95', np.round(np.percentile(dP, [5, 50, 95]), 1), sc, flush=True)
    json.dump(res, open(sys.argv[3], 'w'), indent=1)
