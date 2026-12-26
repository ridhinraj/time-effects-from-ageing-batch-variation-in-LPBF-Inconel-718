"""Prior mass of the validity region and prior-predictive hardness per model (review response).
For N prior draws: fraction whose route states are inside the surrogate box, and fraction that also pass the
r >= RMIN bound at 720 C/8 h. log Z_conditional = log Z_reported - log P(valid). Also saves prior-predictive HV."""
import os, sys, json, pickle, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import infer, infer6

EC, EI = pickle.load(open('../runs/ens_chain5.pkl', 'rb')), pickle.load(open('../runs/ens_iso3.pkl', 'rb'))
N = int(sys.argv[1]); out = sys.argv[2]
rng = np.random.default_rng(3)
res = {}
for m in ['Mnull', 'M0', 'M1', 'M2', 'M0+M2', 'M4']:
    M = infer6.build(m, EC, EI)
    pt = infer.prior_transform_factory(M.sp)
    nbox = nval = 0; P = []
    for i in range(N):
        th = pt(rng.random(len(M.sp)))
        p0 = infer.Model.predict(M, th)          # box check only (no validity bound)
        if p0 is None:
            continue
        nbox += 1
        p = M.predict(th)
        if p is not None:
            nval += 1; P.append(p)
    P = np.array(P)
    res[m] = dict(N=N, P_box=nbox / N, P_valid=nval / N, P_valid_given_box=nval / max(nbox, 1),
                  log_P_valid=float(np.log(nval / N)),
                  prior_pred_5_50_95=np.percentile(P, [5, 50, 95], 0).round(1).tolist())
    print(m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[m].items() if k != 'prior_pred_5_50_95'}, flush=True)
json.dump(res, open(out, 'w'), indent=1)
