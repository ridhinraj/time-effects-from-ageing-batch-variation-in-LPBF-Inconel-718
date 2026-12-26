"""Held-out check from the blueprint: fit without the late coupons L5, L6, L15 and L7 (their hardness is
removed from the likelihood by giving them an infinite measurement variance; literature data kept), then
score each mechanism's posterior predictive on those four [EXP] values.
usage: holdout.py model chain_pkl iso_pkl out nlive seed"""
import sys, pickle, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import infer, infer4, infer5, data

HOLD = ['L5', 'L6', 'L15', 'L7']

if __name__ == '__main__':
    m, cp, ip, out, nl, seed = sys.argv[1:7]
    import dynesty
    EC, EI = pickle.load(open(cp, 'rb')), pickle.load(open(ip, 'rb'))
    M = infer5.Joint5(m, EC, EI)
    ids = [a[0] for a in data.AGED]
    hi = [ids.index(k) for k in HOLD]
    se_true = M.se.copy()
    M.se = M.se.copy(); M.se[hi] = 1e6
    pt = infer.prior_transform_factory(M.sp)
    s = dynesty.NestedSampler(M.loglike, pt, len(M.sp), nlive=int(nl), sample='rslice', bound='multi',
                              rstate=np.random.default_rng(int(seed)))
    s.run_nested(dlogz=0.3, print_progress=False)
    r = s.results
    w = np.exp(r.logwt - r.logz[-1])
    eq = dynesty.utils.resample_equal(r.samples, w / w.sum(), rstate=np.random.default_rng(int(seed)))
    rng = np.random.default_rng(0)
    dr = eq[rng.choice(len(eq), min(600, len(eq)), replace=False)]
    P = np.array([M.predict(t) for t in dr])[:, hi]
    sc = dr[:, M.names.index('sigc')]
    v = se_true[hi] ** 2 + sc[:, None] ** 2 + infer.SUR_VAR
    y = M.hv[hi]
    lp = -0.5 * ((y - P) ** 2 / v + np.log(2 * np.pi * v))
    lpd = np.log(np.mean(np.exp(lp - lp.max(0)), 0)) + lp.max(0)
    ypp = P + rng.normal(0, 1, P.shape) * np.sqrt(v)
    lo, hi90 = np.percentile(ypp, 5, 0), np.percentile(ypp, 95, 0)
    np.savez(out, samples=eq, names=M.names, logz=r.logz[-1], lpd=lpd, pred_med=np.median(P, 0), lo=lo, hi=hi90, y=y)
    print(m, 'held-out', HOLD, 'obs', np.round(y, 0).tolist(), 'pred', np.round(np.median(P, 0), 0).tolist(),
          '90%', [f'{a:.0f}-{b:.0f}' for a, b in zip(lo, hi90)], 'lpd', np.round(lpd, 2).tolist(), 'sum %.2f' % lpd.sum())
