"""Synthetic recovery (identifiability) test for the final-round model comparison.
A 'truth' parameter vector is drawn from the final posterior of one mechanism; synthetic [SIM] hardness
for the 12 aged coupons is generated with the same surrogate plus coupon noise (sigc) and the measured SE,
then every candidate mechanism is refitted (real literature data kept). The question is whether the
evidence picks the generating mechanism with 12 coupons. Generation and fit use the same surrogate, so this
tests identifiability of the design, not surrogate accuracy.
usage: recover.py truth_model truth_npz rep fit_model chain_pkl iso_pkl out nlive"""
import sys, pickle, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import infer, infer4, infer5


def synth(truth_model, truth_npz, rep, EC, EI):
    d = np.load(truth_npz)
    S, n = d['samples'], list(d['names'])
    rng = np.random.default_rng(1000 + rep)
    key = {'M0': 'dT_B', 'M2': 'dlogN', 'M1': 'dx0'}.get(truth_model)
    if key:   # take a draw with a clearly non-zero effect, so the test is not trivially null
        x = S[:, n.index(key)]
        thr = np.percentile(np.abs(x), 50)
        S = S[np.abs(x) > thr]
    th = S[rng.integers(len(S))]
    M = infer5.Joint5(truth_model, EC, EI)
    mu = M.predict(th)
    sc = th[n.index('sigc')]
    y = mu + rng.normal(0, 1, mu.shape) * np.sqrt(sc ** 2 + M.se ** 2)
    return y, th, n


if __name__ == '__main__':
    tm, tnpz, rep, fm, cp, ip, out, nl = sys.argv[1:9]
    import dynesty
    EC, EI = pickle.load(open(cp, 'rb')), pickle.load(open(ip, 'rb'))
    y, th, tn = synth(tm, tnpz, int(rep), EC, EI)
    M = infer5.Joint5(fm, EC, EI)
    M.hv = y
    pt = infer.prior_transform_factory(M.sp)
    s = dynesty.NestedSampler(M.loglike, pt, len(M.sp), nlive=int(nl), sample='rslice', bound='multi',
                              rstate=np.random.default_rng(int(rep)))
    s.run_nested(dlogz=0.3, print_progress=False)
    r = s.results
    np.savez(out, y=y, truth=th, truth_names=tn, logz=r.logz[-1], logzerr=r.logzerr[-1])
    print('truth', tm, 'rep', rep, 'fit', fm, 'logZ %.2f +- %.2f' % (r.logz[-1], r.logzerr[-1]), 'y', np.round(y, 0).tolist())
