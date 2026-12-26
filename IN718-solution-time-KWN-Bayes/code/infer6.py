"""Review-response fits (24 Dec 2026): infer5 (final priors + validity bound) with switchable settings, via env vars:
  RMIN   validity bound on mean radius at 720 C/8 h, m (default 1e-9; 0 disables)
  DTB    half-range of the batch-B offset prior, K (default 45)
  QLO    lower bound of Q, kJ/mol (default 150; 110 = the wider range)
  SURVAR surrogate variance in the likelihood, HV^2 (default 36)
  DROP   comma list of coupons removed from the hardness likelihood (infinite variance; their log-variance term
         is identical for every model, so evidence differences are unaffected)
Model names may be combined with '+', e.g. M0+M2.
How the validity bound enters: it ZEROES the likelihood outside the valid region, so the returned log Z is
log( P_prior(valid) * Z_conditional ). prior_mass.py estimates P_prior(valid) per model, so either form can be reported.
usage: infer6.py model chain_pkl iso_pkl out nlive seed"""
import os, sys, pickle, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import infer, infer4, infer5, data

infer5.RMIN = float(os.environ.get('RMIN', '1e-9'))
d = float(os.environ.get('DTB', '45'))
infer.EXTRA['M0'] = [('dT_B', 'U', -d, d)]
infer.SHARED[1] = ('Q', 'U', float(os.environ.get('QLO', '150')), 280.)
DROP = [k for k in os.environ.get('DROP', '').split(',') if k]
infer.SUR_VAR = float(os.environ.get('SURVAR', '36'))   # surrogate variance, HV^2


def build(model, EC, EI):
    M = infer5.Joint5(model, EC, EI)
    ids = [a[0] for a in data.AGED]
    if DROP:
        M.se = M.se.copy()
        for k in DROP:
            M.se[ids.index(k)] = 1e6
    return M


if __name__ == '__main__':
    import dynesty
    m, cp, ip, out, nl, seed = sys.argv[1:7]
    EC, EI = pickle.load(open(cp, 'rb')), pickle.load(open(ip, 'rb'))
    M = build(m, EC, EI)
    pt = infer.prior_transform_factory(M.sp)
    s = dynesty.NestedSampler(M.loglike, pt, len(M.sp), nlive=int(nl), sample='rslice', bound='multi',
                              rstate=np.random.default_rng(int(seed)))
    s.run_nested(dlogz=0.3, print_progress=False)
    r = s.results
    w = np.exp(r.logwt - r.logz[-1])
    eq = dynesty.utils.resample_equal(r.samples, w / w.sum(), rstate=np.random.default_rng(int(seed)))
    np.savez(out, samples=eq, names=M.names, logz=r.logz[-1], logzerr=r.logzerr[-1],
             settings=str(dict(RMIN=infer5.RMIN, DTB=d, QLO=infer.SHARED[1][2], DROP=DROP, SURVAR=infer.SUR_VAR)))
    print(m, dict(RMIN=infer5.RMIN, DTB=d, QLO=infer.SHARED[1][2], DROP=DROP, SURVAR=infer.SUR_VAR),
          'logZ %.2f +- %.2f' % (r.logz[-1], r.logzerr[-1]), 'ncall', int(np.sum(r.ncall)), flush=True)
