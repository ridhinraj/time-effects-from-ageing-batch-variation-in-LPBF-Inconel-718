"""Merge training sets into the widened box and train an ensemble (OMP threads set by caller)."""
import sys, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import surrogate
out_npz, ens_out, ns = sys.argv[1], sys.argv[2], int(sys.argv[3])
Xs, Ys, box = [], [], None
for f in sys.argv[4:]:
    d = np.load(f); Xs.append(d['X']); Ys.append(d['Y'])
    if box is None or 'n_target' in d.files: box = d['box']
np.savez(out_npz, X=np.vstack(Xs), Y=np.vstack(Ys), box=box)
ens, Xte, Yte, Tte = surrogate.train(out_npz, ens_out, n_members=5, hidden=(128, 128, 128), ns=ns)
P, S = ens.predict(Xte, return_std=True); err = P - Tte
m = Yte[:, ns - 1] > 0.02
print(ens_out, 'n', sum(len(x) for x in Xs), 'log10 r RMSE (f>0.02)', np.sqrt((err[m][:, ns:] ** 2).mean(0)).round(3),
      'sqrt f RMSE', np.sqrt((err[:, :ns] ** 2).mean(0)).round(4))
