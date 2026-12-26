"""Stage 2: Bayesian fit of the 12 aged HV values (+ 2 solution-annealed references) and
mechanism comparison by nested sampling (dynesty) on the [ML] surrogate.

Mechanisms (route-level differences that are switched on):
  Mnull : no difference between solution runs or ageing batches
  M0    : ageing-batch temperature offset dT_B for batch B (S3 coupons)
  M1    : different hardening solute in solution after 3 h (dx0, shared by S2 and S3)
  M2    : different effective nucleation-site density after 3 h (dlogN, shared by S2 and S3)
  M4    : Nb segregation retained after 1 h only (two-compartment amplitude a1 for S1)
Shared: KWN kinetics/thermodynamics, strength (K, rc), Hall-Petch coefficient, coupon noise.
"""
import sys, pickle, json, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kwn, data
import surrogate  # noqa: needed for unpickling

SUR_VAR = 6.0 ** 2   # surrogate HV error variance (held-out RMSE ~4-8 HV) [ML]
SHARED = [  # name, kind, a, b
    ('logD720', 'U', -20.5, -18.5), ('Q', 'U', 150., 280.), ('sigma', 'U', 0.06, 0.14),
    ('feq720', 'U', 0.10, 0.20), ('Tsolv', 'U', 880., 940.), ('logN0', 'U', 20., 27.),
    ('x0', 'U', 0.047, 0.054), ('K', 'U', 200., 1500.), ('rc_nm', 'U', 2., 30.),
    ('kHP', 'U', 0.031, 0.459), ('sigc', 'U', 0., 40.),
    ('b1', 'N', 198.87, 4.20), ('b3', 'N', 183.37, 3.89), ('offS2', 'N', 0., 10.)]
EXTRA = {'M0': [('dT_B', 'U', -30., 30.)], 'M1': [('dx0', 'U', -0.006, 0.006)],
         'M2': [('dlogN', 'U', -3., 3.)], 'M4': [('a1', 'U', 0., 0.15)], 'Mnull': []}


def spec(model):
    s = list(SHARED)
    for m in model.split('+'):
        s += EXTRA[m]
    return s


def prior_transform_factory(sp):
    from scipy.stats import norm
    def pt(u):
        x = np.empty_like(u)
        for i, (n, k, a, b) in enumerate(sp):
            x[i] = a + u[i] * (b - a) if k == 'U' else norm.ppf(u[i], a, b)
        return x
    return pt


class Model:
    def __init__(self, model, ens):
        self.sp = spec(model)
        self.names = [s[0] for s in self.sp]
        self.ens = ens
        self.box = ens.box
        A = data.AGED
        self.idx = np.array([a[3] for a in A])
        self.run = [a[1] for a in A]
        self.hv = np.array([a[4] for a in A])
        self.se = np.array([a[5] for a in A])
        self.d = np.array([a[6] for a in A]) * 1e-6

    def get(self, th, k, default=0.0):
        return th[self.names.index(k)] if k in self.names else default

    def predict(self, th):
        g = lambda k, dflt=0.0: self.get(th, k, dflt)
        base_in = [g('logD720'), g('Q'), g('sigma'), g('feq720'), g('Tsolv')]
        x0, lN = g('x0'), g('logN0')
        dx0, dlN, dTB, a1 = g('dx0'), g('dlogN'), g('dT_B'), g('a1')
        rows = [base_in + [lN, x0 * (1 + a1), 0.0], base_in + [lN, x0 * (1 - a1), 0.0],
                base_in + [lN + dlN, x0 + dx0, 0.0],          # S2: 3 h solution, batch A
                base_in + [lN + dlN, x0 + dx0, dTB]]          # S3: 3 h solution, batch B
        X = np.array(rows)
        if np.any(X < self.box[:, 0]) or np.any(X > self.box[:, 1]):
            return None
        f, r = self.ens.states(X)
        dhv = kwn.strength_HV(f, r, g('K'), g('rc_nm') * 1e-9)
        dS1 = 0.5 * (dhv[0] + dhv[1])
        kHP = g('kHP')
        hp = lambda d, dref: kHP * (d ** -0.5 - dref ** -0.5)
        pred = np.empty(len(self.hv))
        for i, (rn, j) in enumerate(zip(self.run, self.idx)):
            if rn == 'S1':
                pred[i] = g('b1') + hp(self.d[i], data.BASE['S1'][2] * 1e-6) + dS1[j]
            elif rn == 'S3':
                pred[i] = g('b3') + hp(self.d[i], data.BASE['S3'][2] * 1e-6) + dhv[3][j]
            else:
                pred[i] = g('b3') + g('offS2') + hp(self.d[i], data.BASE['S3'][2] * 1e-6) + dhv[2][j]
        return pred

    def loglike(self, th):
        p = self.predict(th)
        if p is None:
            return -1e300
        v = self.se ** 2 + self.get(th, 'sigc') ** 2 + SUR_VAR
        return float(-0.5 * np.sum((self.hv - p) ** 2 / v + np.log(2 * np.pi * v)))


def run(model, ensfile, out, nlive=500, seed=1):
    import dynesty
    with open(ensfile, 'rb') as fh:
        ens = pickle.load(fh)
    M = Model(model, ens)
    pt = prior_transform_factory(M.sp)
    s = dynesty.NestedSampler(M.loglike, pt, len(M.sp), nlive=nlive, sample='rwalk',
                              rstate=np.random.default_rng(seed))
    s.run_nested(dlogz=0.3, print_progress=False)
    r = s.results
    w = np.exp(r.logwt - r.logz[-1])
    eq = dynesty.utils.resample_equal(r.samples, w / w.sum(), rstate=np.random.default_rng(seed))
    np.savez(out, samples=eq, names=M.names, logz=r.logz[-1], logzerr=r.logzerr[-1],
             neval=np.sum(r.ncall))
    print(model, 'logZ %.2f +- %.2f' % (r.logz[-1], r.logzerr[-1]), 'ncall', np.sum(r.ncall))


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 500,
        int(sys.argv[5]) if len(sys.argv) > 5 else 1)
