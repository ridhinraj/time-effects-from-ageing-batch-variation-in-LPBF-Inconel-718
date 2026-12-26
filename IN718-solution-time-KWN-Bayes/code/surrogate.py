"""[ML] Deep-ensemble MLP surrogate of the KWN chain (Strategy A: descriptors, then HV).
Inputs: 8 KWN inputs scaled to [0,1] on the prior box.
Outputs (12): sqrt(f) and log10(r[m]) at the six withdrawal points.
HV is computed afterwards from (f, r) with the analytic strength model, so strength
parameters are not inside the surrogate."""
import sys, pickle, numpy as np
from sklearn.neural_network import MLPRegressor

BOXFILE = None


def targets(Y, ns=6):
    f = np.clip(Y[:, 0:ns], 0, None)
    r = np.clip(Y[:, ns:2 * ns], 2e-10, 3e-7)
    return np.hstack([np.sqrt(f), np.log10(r)])


class Ensemble:
    def __init__(self, box, members):
        self.box = box
        self.lo, self.span = box[:, 0], box[:, 1] - box[:, 0]
        self.members = members  # list of (coefs, intercepts, ymu, ysd)

    def predict(self, X, return_std=False):
        U = (np.atleast_2d(X) - self.lo) / self.span
        outs = []
        for W, b, mu, sd in self.members:
            h = U
            for i in range(len(W) - 1):
                h = np.maximum(h @ W[i] + b[i], 0)
            outs.append((h @ W[-1] + b[-1]) * sd + mu)
        outs = np.array(outs)
        m = outs.mean(0)
        return (m, outs.std(0)) if return_std else m

    def states(self, X):
        y = self.predict(X)
        ns = y.shape[1] // 2
        f = np.clip(y[:, :ns], 0, None) ** 2
        r = 10 ** y[:, ns:]
        return f, r


def train(npz, out, n_members=5, hidden=(128, 128, 128), test_frac=0.15, seed=0, ns=6):
    d = np.load(npz)
    X, Y, box = d['X'], d['Y'], d['box']
    T = targets(Y, ns)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    nt = int(test_frac * len(X))
    te, tr = idx[:nt], idx[nt:]
    U = (X - box[:, 0]) / (box[:, 1] - box[:, 0])
    mu, sd = T[tr].mean(0), T[tr].std(0) + 1e-9
    members = []
    for m in range(n_members):
        bs = rng.choice(tr, len(tr), replace=True)   # bootstrap + random init = deep ensemble
        net = MLPRegressor(hidden_layer_sizes=hidden, activation='relu', alpha=1e-5,
                           learning_rate_init=1e-3, max_iter=1500, early_stopping=True,
                           validation_fraction=0.1, n_iter_no_change=40, random_state=seed + m)
        net.fit(U[bs], (T[bs] - mu) / sd)
        members.append(([w.copy() for w in net.coefs_], [b.copy() for b in net.intercepts_], mu, sd))
    ens = Ensemble(box, members)
    with open(out, 'wb') as fh:
        pickle.dump(ens, fh)
    return ens, X[te], Y[te], T[te]
