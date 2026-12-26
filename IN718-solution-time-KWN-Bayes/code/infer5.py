"""Final-round fit with a model-validity constraint.
Diagnosis (22 Dec 2026): the largest surrogate-vs-KWN hardness errors (17-34 HV) came from posterior draws in which
the ageing-chain states have a gamma'' mean radius of 0.5-0.8 nm after 720 C/8 h (site densities 10^26-10^27 m^-3).
Precipitates that small are below the size where classical nucleation theory and a continuum Gibbs-Thomson
treatment are meaningful (a few unit cells), so those states are outside the validity of the KWN model itself,
not physically supported solutions. Constraint added: every route state must have a mean radius >= 1 nm at
720 C/8 h. This is a model-validity bound, not a data value. Everything else as infer4."""
import sys, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import infer4

RMIN = 1e-9


class _Spy:
    def __init__(self, ens):
        self.ens, self.box, self.last = ens, ens.box, None

    def states(self, X):
        f, r = self.ens.states(X)
        self.last = r
        return f, r

    def __getattr__(self, k):
        return getattr(self.ens, k)


class Joint5(infer4.Joint4):
    def __init__(self, model, ens_chain, ens_iso, use_hv=True):
        super().__init__(model, ens_chain, ens_iso, use_hv)
        self.ens = _Spy(self.ens)

    def predict(self, th):
        p = super().predict(th)
        if p is None or self.ens.last is None:
            return p
        if np.min(self.ens.last[:, 1]) < RMIN:
            return None
        return p


def run(model, chain_pkl, iso_pkl, out, nlive, seed, use_hv):
    import pickle, dynesty, infer
    M = Joint5(model, pickle.load(open(chain_pkl, 'rb')), pickle.load(open(iso_pkl, 'rb')), use_hv)
    pt = infer.prior_transform_factory(M.sp)
    s = dynesty.NestedSampler(M.loglike, pt, len(M.sp), nlive=nlive, sample='rslice', bound='multi',
                              rstate=np.random.default_rng(seed))
    s.run_nested(dlogz=0.3, print_progress=False)
    r = s.results
    w = np.exp(r.logwt - r.logz[-1])
    eq = dynesty.utils.resample_equal(r.samples, w / w.sum(), rstate=np.random.default_rng(seed))
    np.savez(out, samples=eq, names=M.names, logz=r.logz[-1], logzerr=r.logzerr[-1])
    print(model, 'hv' if use_hv else 'lit-only', 'logZ %.2f +- %.2f' % (r.logz[-1], r.logzerr[-1]), 'ncall', np.sum(r.ncall))


if __name__ == '__main__':
    a = sys.argv
    run(a[1], a[2], a[3], a[4], int(a[5]), int(a[6]), a[7] != 'lit')
