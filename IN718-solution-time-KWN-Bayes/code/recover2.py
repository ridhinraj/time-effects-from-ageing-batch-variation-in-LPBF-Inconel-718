"""Expanded recovery study (review response, 24 Dec 2026).
Synthetic [SIM] hardness for the 12 aged coupons is generated with DIRECT KWN including the 55 C/h 720 -> 620 C
furnace cool (not the surrogate, which has isothermal segments only) from a truth drawn
from the final validity-bound posterior (g1_/g2_) of the generating mechanism, plus coupon noise sigc and the
measured SE. Every candidate is then refitted with the surrogate (real literature data kept), so surrogate error is
part of the test. Truth draws: 'clear' = |effect| above the posterior median, 'any' = an unrestricted draw (small
effects included).
usage: recover2.py truth kind rep fit_model chain_pkl iso_pkl out nlive"""
import sys, pickle, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kwn, infer, infer4, infer5, ramp_test

KEYS = ['logD720', 'Q', 'sigma', 'feq720', 'Tsolv', 'logN0', 'x0']


class DirectEns:
    def __init__(self, box):
        self.box = box

    def states(self, X):
        # direct KWN WITH the 720 -> 620 C furnace cool (55 C/h); the fitted surrogate omits it, so the test also
        # covers that model error
        Z = [ramp_test.chain_ramp(kwn.derived(dict(zip(KEYS, x[:7]))), dT=x[7]) for x in X]
        return np.array([z[:, 0] for z in Z]), np.array([z[:, 1] for z in Z])


def synth(truth, kind, rep, EC, EI):
    S = np.vstack([np.load(f'../runs/g{s}_{truth}.npz')['samples'] for s in (1, 2)])
    n = list(np.load(f'../runs/g1_{truth}.npz')['names'])
    rng = np.random.default_rng(5000 + 97 * rep + (0 if kind == 'any' else 1))
    key = {'M0': 'dT_B', 'M2': 'dlogN', 'M1': 'dx0'}.get(truth)
    if key and kind == 'clear':
        x = np.abs(S[:, n.index(key)])
        S = S[x > np.median(x)]
    M = infer5.Joint5(truth, EC, EI)
    M.ens = infer5._Spy(DirectEns(EC.box))
    for _ in range(50):     # a draw whose direct-KWN states are in the box and valid
        th = S[rng.integers(len(S))]
        mu = M.predict(th)
        if mu is not None:
            break
    sc = th[n.index('sigc')]
    y = mu + rng.normal(0, 1, mu.shape) * np.sqrt(sc ** 2 + M.se ** 2)
    eff = th[n.index(key)] if key else 0.0
    return y, eff


if __name__ == '__main__':
    import dynesty
    tm, kind, rep, fm, cp, ip, out, nl = sys.argv[1:9]
    EC, EI = pickle.load(open(cp, 'rb')), pickle.load(open(ip, 'rb'))
    y, eff = synth(tm, kind, int(rep), EC, EI)
    M = infer5.Joint5(fm, EC, EI)
    M.hv = y
    pt = infer.prior_transform_factory(M.sp)
    s = dynesty.NestedSampler(M.loglike, pt, len(M.sp), nlive=int(nl), sample='rslice', bound='multi',
                              rstate=np.random.default_rng(int(rep)))
    s.run_nested(dlogz=0.3, print_progress=False)
    r = s.results
    np.savez(out, y=y, effect=eff, logz=r.logz[-1], logzerr=r.logzerr[-1])
    print('truth', tm, kind, 'rep', rep, 'effect %.4g' % eff, 'fit', fm, 'logZ %.2f +- %.2f' % (r.logz[-1], r.logzerr[-1]), flush=True)
