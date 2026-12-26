"""Final round of the joint fit.
Changes from infer3 (widened box): the activation energy keeps its physically supported range
(150-280 kJ/mol; JMRT 2023 apparent 157-160, bulk Nb diffusion higher), because the widened
fit drove Q to the 110 kJ/mol edge to absorb the weak temperature dependence of the direct-aged
JMRT sizes. That misfit is instead absorbed by a learned model-discrepancy scale sjm on the
JMRT radii (log-normal, U[0.05, 0.5]). Nested sampling uses slice sampling with 1000 live points
to explore the under-/over-ageing modes consistently."""
import sys, pickle, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import infer, infer2, infer3  # noqa: infer3 sets the widened box

infer.SHARED[1] = ('Q', 'U', 150., 280.)
infer2.LIT_PARAMS.append(('sjm', 'U', 0.05, 0.5))


class Joint4(infer2.Joint):
    def lit_loglike(self, th):
        s = self.get(th, 'sjm')
        old = infer2.SIG['jm']
        infer2.SIG['jm'] = s
        ll = super().lit_loglike(th)
        infer2.SIG['jm'] = old
        if ll < -1e299:
            return ll
        return ll - len(infer2.REQ) * np.log(s)   # normalisation of the free discrepancy scale


def run(model, chain_pkl, iso_pkl, out, nlive, seed, use_hv):
    import dynesty
    M = Joint4(model, pickle.load(open(chain_pkl, 'rb')), pickle.load(open(iso_pkl, 'rb')), use_hv)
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
