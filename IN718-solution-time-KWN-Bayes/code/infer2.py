"""Stage 1 + Stage 2 jointly: literature gamma'' data [LIT] constrain the shared kinetic
parameters while the 12 aged HV values [EXP] are used for the mechanism comparison.
Sequential Bayes (literature first, then HV) is equivalent to this joint fit.

Literature data
  JMRT 2023 (10.1016/j.jmrt.2023.10.267) Table 1: direct-aged SLM IN718, gamma'' length L and
    aspect ratio q at 700-850 C for 0.5-2 h -> equivalent-sphere radius r_eq = L (3q/16)^(1/3).
    Own nucleation-site density and solute level (as-built state, Laves present).
  Drexler et al. 2018 (10.1016/j.msea.2018.03.013) Table 6 + text: forged Alloy 718 after
    720 C/8 h + 620 C/8 h: mean radius ~9 nm (APT, gamma'+gamma'' average), volume fraction
    0.22-0.23 (SANS/APT sum), number density ~1e23 m^-3 (APT; MatCalc 3e22).
Measurement-model uncertainties are assumptions: 15% on JMRT r_eq, 20% on Drexler r,
0.02 on f, 0.5 decade on Nv.
"""
import sys, pickle, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kwn, data, infer, surrogate  # noqa

JMRT = [(700, 0.5, 46.34, 0.26), (700, 0.75, 50.64, 0.27), (700, 1, 53.37, 0.27), (700, 2, 60.87, 0.27),
        (750, 0.5, 48.92, 0.25), (750, 0.75, 57.36, 0.25), (750, 1, 63.15, 0.25), (750, 2, 77.64, 0.26),
        (800, 0.5, 50.34, 0.39), (800, 0.75, 60.34, 0.41), (800, 1, 67.16, 0.41), (800, 2, 85.34, 0.41),
        (850, 0.5, 50.75, 0.43), (850, 0.75, 62.42, 0.42), (850, 1, 75.64, 0.43), (850, 2, 97.34, 0.43)]
TIMES = [0.5, 0.75, 1, 2]
REQ = np.array([L * (3 * q / 16) ** (1 / 3) * 1e-9 for _, _, L, q in JMRT])
TEMPS = [700, 750, 800, 850]
DREX = dict(r=9e-9, f=0.225, logN=23.0)
SIG = dict(jm=0.15, dr=0.20, df=0.02, dN=0.5)

infer.SHARED[0] = ('logD720', 'U', -20.5, -17.5)
infer.SHARED[3] = ('feq720', 'U', 0.10, 0.25)
LIT_PARAMS = [('logN0_DA', 'U', 20., 27.), ('x0_DA', 'U', 0.045, 0.056),
              ('logN0_W', 'U', 20., 27.), ('x0_W', 'U', 0.045, 0.056)]


class Joint(infer.Model):
    def __init__(self, model, ens_chain, ens_iso, use_hv=True):
        super().__init__(model, ens_chain)
        self.sp = self.sp + LIT_PARAMS
        self.names = [s[0] for s in self.sp]
        self.iso = ens_iso
        self.use_hv = use_hv

    def lit_loglike(self, th):
        g = lambda k: self.get(th, k)
        base = [g('logD720'), g('Q'), g('sigma'), g('feq720'), g('Tsolv')]
        Xi = np.array([base + [g('logN0_DA'), g('x0_DA'), T] for T in TEMPS])
        Xc = np.array([base + [g('logN0_W'), g('x0_W'), 0.0]])
        if (np.any(Xi < self.iso.box[:, 0]) or np.any(Xi > self.iso.box[:, 1]) or
                np.any(Xc < self.ens.box[:, 0]) or np.any(Xc > self.ens.box[:, 1])):
            return -1e300
        y = self.iso.predict(Xi)
        r = (10 ** y[:, 4:8]).ravel()                       # rows = T, cols = times
        ll = -0.5 * np.sum((np.log(np.maximum(r, 1e-12)) - np.log(REQ)) ** 2 / SIG['jm'] ** 2)
        yc = self.ens.predict(Xc)[0]
        f_end = max(yc[5], 0) ** 2
        r_end = 10 ** yc[11]
        ll += -0.5 * ((np.log(r_end) - np.log(DREX['r'])) / SIG['dr']) ** 2
        ll += -0.5 * ((f_end - DREX['f']) / SIG['df']) ** 2
        return float(ll)

    def loglike(self, th):
        ll = self.lit_loglike(th)
        if ll < -1e299:
            return ll
        return ll + (super().loglike(th) if self.use_hv else 0.0)


def run(model, chain_pkl, iso_pkl, out, nlive=500, seed=1, use_hv=True):
    import dynesty
    ec = pickle.load(open(chain_pkl, 'rb'))
    ei = pickle.load(open(iso_pkl, 'rb'))
    M = Joint(model, ec, ei, use_hv)
    pt = infer.prior_transform_factory(M.sp)
    s = dynesty.NestedSampler(M.loglike, pt, len(M.sp), nlive=nlive, sample='rwalk',
                              rstate=np.random.default_rng(seed))
    s.run_nested(dlogz=0.3, print_progress=False)
    r = s.results
    w = np.exp(r.logwt - r.logz[-1])
    eq = dynesty.utils.resample_equal(r.samples, w / w.sum(), rstate=np.random.default_rng(seed))
    np.savez(out, samples=eq, names=M.names, logz=r.logz[-1], logzerr=r.logzerr[-1])
    print(model, 'hv' if use_hv else 'lit-only', 'logZ %.2f +- %.2f' % (r.logz[-1], r.logzerr[-1]), 'ncall', np.sum(r.ncall))


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]),
        sys.argv[7] != 'lit')
