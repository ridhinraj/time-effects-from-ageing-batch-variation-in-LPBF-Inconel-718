"""Posterior checks for the joint (literature + HV) fits: per-coupon posterior predictive,
L7 leave-one-out density, discriminating-experiment prediction, and direct-KWN validation of
both surrogates at posterior draws. Outputs are [SIM]/[ML]."""
import sys, json, pickle, numpy as np
from multiprocessing import Pool
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kwn, data, infer, infer2, surrogate  # noqa
import infer3, infer4, infer5  # noqa: final priors + r >= 1 nm validity bound

EC = pickle.load(open(sys.argv[1], 'rb'))
EI = pickle.load(open(sys.argv[2], 'rb'))
PFX, OUT = sys.argv[3], sys.argv[4]
MODELS = sys.argv[5].split(',')
rng = np.random.default_rng(0)


def direct(args):
    model, th = args
    M = infer5.Joint5(model, EC, EI)
    g = lambda k: M.get(th, k)
    base = dict(logD720=g('logD720'), Q=g('Q'), sigma=g('sigma'), feq720=g('feq720'), Tsolv=g('Tsolv'))
    hv = []
    for lN, x0, dT in [(g('logN0'), g('x0') * (1 + g('a1')), 0), (g('logN0'), g('x0') * (1 - g('a1')), 0),
                       (g('logN0') + g('dlogN'), g('x0') + g('dx0'), 0),
                       (g('logN0') + g('dlogN'), g('x0') + g('dx0'), g('dT_B'))]:
        z = kwn.chain_states(kwn.derived(dict(base, logN0=lN, x0=x0)), dT=dT)
        hv.append(kwn.strength_HV(z[:, 0], z[:, 1], g('K'), g('rc_nm') * 1e-9))
    p = kwn.derived(dict(base, logN0=g('logN0_DA'), x0=g('x0_DA')))
    rj = np.array([kwn.iso_states(p, T)[:, 1] for T in infer2.TEMPS]).ravel()
    return np.array(hv), rj


if __name__ == '__main__':
    res = {}
    i7 = [a[0] for a in data.AGED].index('L7')
    for m in MODELS:
        d = np.load(PFX + m + '.npz')
        S = d['samples']
        M = infer5.Joint5(m, EC, EI)
        draws = S[rng.choice(len(S), 400, replace=False)]
        P = np.array([M.predict(t) for t in draws])
        sc = draws[:, M.names.index('sigc')]
        Ppp = P + rng.normal(0, 1, P.shape) * np.sqrt(sc[:, None] ** 2 + infer.SUR_VAR)
        v7 = M.se[i7] ** 2 + sc ** 2 + infer.SUR_VAR
        lp7 = -0.5 * ((M.hv[i7] - P[:, i7]) ** 2 / v7 + np.log(2 * np.pi * v7))
        loo7 = -(np.log(np.mean(np.exp(-lp7 - (-lp7).max()))) + (-lp7).max())
        disc = []
        for t in draws[:300]:
            g = lambda k: M.get(t, k)
            b = [g('logD720'), g('Q'), g('sigma'), g('feq720'), g('Tsolv')]
            X = np.array([b + [g('logN0'), g('x0'), 0.0], b + [g('logN0') + g('dlogN'), g('x0') + g('dx0'), 0.0]])
            X = np.clip(X, EC.box[:, 0], EC.box[:, 1])
            f, r = EC.states(X)
            h = kwn.strength_HV(f, r, g('K'), g('rc_nm') * 1e-9)
            disc.append([h[1][1] - h[0][1], r[0][1] * 1e9, r[1][1] * 1e9, f[0][1], np.sqrt(r[0][1] / (g('rc_nm') * 1e-9))])
        disc = np.array(disc)
        with Pool(3) as pool:
            out = pool.map(direct, [(m, t) for t in draws[:24]])
        hvK = np.array([o[0] for o in out])
        rjK = np.array([o[1] for o in out])
        sur_hv, sur_rj = [], []
        for t in draws[:24]:
            g = lambda k: M.get(t, k)
            b = [g('logD720'), g('Q'), g('sigma'), g('feq720'), g('Tsolv')]
            X = np.array([b + [g('logN0'), g('x0') * (1 + g('a1')), 0.0], b + [g('logN0'), g('x0') * (1 - g('a1')), 0.0],
                          b + [g('logN0') + g('dlogN'), g('x0') + g('dx0'), 0.0],
                          b + [g('logN0') + g('dlogN'), g('x0') + g('dx0'), g('dT_B')]])
            f, r = EC.states(X)
            sur_hv.append(kwn.strength_HV(f, r, g('K'), g('rc_nm') * 1e-9))
            Xi = np.array([b + [g('logN0_DA'), g('x0_DA'), T] for T in infer2.TEMPS])
            sur_rj.append(EI.states(Xi)[1].ravel())
        e_hv = (np.array(sur_hv) - hvK)[:, [0, 3], :]
        e_rj = np.log(np.array(sur_rj) / rjK)
        res[m] = dict(logz=float(d['logz']), logzerr=float(d['logzerr']), loo_L7=float(loo7),
                      pp_lo=np.percentile(Ppp, 5, 0).tolist(), pp_hi=np.percentile(Ppp, 95, 0).tolist(),
                      pp_med=np.median(P, 0).tolist(),
                      rms_resid=float(np.sqrt(np.mean((M.hv - np.median(P, 0)) ** 2))),
                      disc_dHV=np.percentile(disc[:, 0], [5, 50, 95]).tolist(),
                      r1_720_8=np.percentile(disc[:, 1], [5, 50, 95]).tolist(),
                      r3_720_8=np.percentile(disc[:, 2], [5, 50, 95]).tolist(),
                      f1_720_8=np.percentile(disc[:, 3], [5, 50, 95]).tolist(),
                      P_overaged_720_8=float(np.mean(disc[:, 4] > 1)),
                      kwn_vs_sur_HV_rmse=float(np.sqrt(np.mean(e_hv ** 2))),
                      kwn_vs_sur_logr_rmse=float(np.sqrt(np.mean(e_rj ** 2))),
                      jmrt_fit_logr_rmse=float(np.sqrt(np.mean((np.log(rjK) - np.log(infer2.REQ)) ** 2))),
                      params={k: np.percentile(S[:, i], [5, 50, 95]).tolist() for i, k in enumerate(M.names)})
        print(m, 'logZ %.2f' % res[m]['logz'], 'LOO L7 %.2f' % loo7, 'disc', np.round(res[m]['disc_dHV'], 1),
              'HV err %.1f' % res[m]['kwn_vs_sur_HV_rmse'], 'logr err %.3f' % res[m]['kwn_vs_sur_logr_rmse'],
              'JMRT fit (direct KWN) %.3f' % res[m]['jmrt_fit_logr_rmse'], 'P(over) %.2f' % res[m]['P_overaged_720_8'])
    json.dump(res, open(OUT, 'w'), indent=1)
