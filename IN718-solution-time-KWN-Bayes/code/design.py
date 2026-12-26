"""Pre-posterior design analysis for the two proposed future tests (calculation only, no data).
Test A (re-ageing): a 3 h solution-treated coupon and a 1 h coupon aged together (batch A) at 720 C/8 h;
   outcome = HV(3 h) - HV(1 h), n coupons per route, each with coupon noise sigc (from the posterior) and SE 4 HV.
Test B (gamma'' size): mean gamma'' radius ratio r(3 h)/r(1 h) after 720 C/8 h (e.g. L12 vs L2), measured in log
   with error s_tem (scenario values, not literature numbers).
For each mechanism the predictive distribution comes from its final posterior (infer5 g1_+g2_ samples) through the
ageing-chain surrogate. Outcomes are simulated under each true mechanism, and the Bayes factor between mechanisms is
evaluated from Gaussian-kernel densities of the predictive distributions (posterior-predictive approximation; the
other parameters are not re-updated, which is standard for a first design screen).
usage: design.py chain_pkl iso_pkl out_json"""
import sys, json, pickle, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kwn, infer5

EC, EI = pickle.load(open(sys.argv[1], 'rb')), pickle.load(open(sys.argv[2], 'rb'))
rng = np.random.default_rng(7)
MODELS = ['M0', 'M1', 'M2']


def draws(m, n=1500):
    S = np.vstack([np.load(f'../runs/g{s}_{m}.npz')['samples'] for s in (1, 2)])
    M = infer5.Joint5(m, EC, EI)
    D = S[rng.choice(len(S), n, replace=False)]
    out = []
    for t in D:
        g = lambda k: M.get(t, k)
        b = [g('logD720'), g('Q'), g('sigma'), g('feq720'), g('Tsolv')]
        X = np.array([b + [g('logN0'), g('x0'), 0.0], b + [g('logN0') + g('dlogN'), g('x0') + g('dx0'), 0.0]])
        X = np.clip(X, EC.box[:, 0], EC.box[:, 1])
        f, r = EC.states(X)
        h = kwn.strength_HV(f, r, g('K'), g('rc_nm') * 1e-9)
        out.append([h[1][1] - h[0][1], np.log(r[1][1] / r[0][1]), g('sigc')])
    return np.array(out)


def kde_logpdf(x, mu, s):   # mixture of Gaussians centred on predictive draws, per-draw width s
    z = (x[:, None] - mu[None, :]) / s[None, :]
    lp = -0.5 * z ** 2 - np.log(s[None, :] * np.sqrt(2 * np.pi))
    mx = lp.max(1, keepdims=True)
    return (mx[:, 0] + np.log(np.mean(np.exp(lp - mx), 1)))


P = {m: draws(m) for m in MODELS}
res = {'pred': {m: {'dHV_720_8': np.percentile(P[m][:, 0], [5, 50, 95]).tolist(),
                    'ratio_r_720_8': np.exp(np.percentile(P[m][:, 1], [5, 50, 95])).tolist()} for m in MODELS}}
NS = 4000
scen = []
for test in ['A', 'B', 'A+B']:
    for n in ([1, 2, 3] if 'A' in test else [None]):
        for st in ([0.1, 0.2, 0.3] if 'B' in test else [None]):
            row = dict(test=test, n_per_route=n, s_tem=st)
            for truth in ['M0', 'M2']:
                i = rng.integers(0, len(P[truth]), NS)
                T = P[truth][i]
                lbf = np.zeros(NS)   # ln p(y|M0) - ln p(y|M2)
                for comp in (['A'] if test == 'A' else ['B'] if test == 'B' else ['A', 'B']):
                    if comp == 'A':
                        sd = np.sqrt(2 * (T[:, 2] ** 2 + 16) / n)
                        y = T[:, 0] + rng.normal(0, 1, NS) * sd
                        l = {m: kde_logpdf(y, P[m][:, 0], np.sqrt(2 * (P[m][:, 2] ** 2 + 16) / n)) for m in ('M0', 'M2')}
                    else:
                        y = T[:, 1] + rng.normal(0, st, NS)
                        l = {m: kde_logpdf(y, P[m][:, 1], np.full(len(P[m]), st)) for m in ('M0', 'M2')}
                    lbf += l['M0'] - l['M2']
                sgn = 1 if truth == 'M0' else -1
                row[f'truth_{truth}_median_lnBF_for_truth'] = float(np.median(sgn * lbf))
                row[f'truth_{truth}_P_decisive_right'] = float(np.mean(sgn * lbf > np.log(10)))
                row[f'truth_{truth}_P_misleading'] = float(np.mean(sgn * lbf < -np.log(10)))
            scen.append(row)
            print(row)
res['scenarios'] = scen
print(res['pred'])
json.dump(res, open(sys.argv[3], 'w'), indent=1)
