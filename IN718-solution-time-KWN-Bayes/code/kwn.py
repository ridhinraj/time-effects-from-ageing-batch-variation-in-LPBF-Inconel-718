"""Pseudo-binary KWN model for gamma'' (+gamma') precipitation in LPBF IN718.

Work 2 forward model.  All quantities SI.  Data tags: parameters marked [LIT] come from
the full-text register (sheet Fulltext_params); [ASSUMPTION] are modelling choices that are
calibrated or given wide priors; nothing here is experimental data.

Lumped-solute assumption [ASSUMPTION]: the hardening solute X = Nb+Ti+Al forms Ni3X (x_p = 0.25),
so f is the combined gamma''+gamma' volume fraction (Drexler 2018: gamma' follows gamma'').
Classical nucleation + diffusion-controlled growth with Gibbs-Thomson (Myhr-Grong form),
Lagrangian size classes, explicit adaptive time stepping.
"""
import numpy as np
from numba import njit

R = 8.314462618
KB = 1.380649e-23
NA = 6.02214076e23
VAT = 1.17e-29          # matrix atomic volume, a = 0.360 nm fcc  [ASSUMPTION, a from fcc Ni-base]
VM = 7.0e-6             # molar volume of precipitate per mole of atoms [ASSUMPTION]
XP = 0.25               # Ni3X stoichiometry
T720 = 993.15


@njit(cache=True)
def _xeq(T, xeq720, H):
    return xeq720 * np.exp(-(H / R) * (1.0 / T - 1.0 / T720))


@njit(cache=True)
def run_segments(x0, temps, durs, D720, Q, sigma, xeq720, H, Nsites,
                 cfl=0.4, xtol=0.01, nb=300, rlo=2.0e-10, rhi=3.0e-7):
    """Eulerian KWN on a log-spaced radius grid (finite-volume upwind, Myhr-Grong type).
    Piecewise-isothermal schedule; returns per segment end: f, number-mean r, Nv, x.
    Between segments the alloy is cooled to RT and reheated; no evolution is assumed
    during these transients [ASSUMPTION]."""
    edges = np.exp(np.linspace(np.log(rlo), np.log(rhi), nb + 1))
    rc = np.sqrt(edges[:-1] * edges[1:])
    dr = edges[1:] - edges[:-1]
    n = np.zeros(nb)          # number density per bin (m^-3)
    flux = np.zeros(nb + 1)
    nseg = temps.shape[0]
    res = np.zeros((nseg, 4))
    a = VAT ** (1.0 / 3.0)
    vol = 4.0 / 3.0 * np.pi * rc ** 3
    for s in range(nseg):
        T = temps[s]
        D = D720 * np.exp(-(Q / R) * (1.0 / T - 1.0 / T720))
        xe = _xeq(T, xeq720, H)
        gt = 2.0 * sigma * VM / (R * T)
        t = 0.0
        tend = durs[s]
        dtp = 1e-3
        while t < tend:
            fv = 0.0
            for i in range(nb):
                fv += n[i] * vol[i]
            x = (x0 - XP * fv) / (1.0 - fv)
            if x < 1e-9:
                x = 1e-9
            # nucleation
            J = 0.0
            ib = -1
            if x > xe * 1.0001:
                dgv = -(R * T / VM) * (XP * np.log(x / xe) + (1.0 - XP) * np.log((1.0 - x) / (1.0 - xe)))
                if dgv < 0.0:
                    rstar = -2.0 * sigma / dgv
                    dGs = 16.0 * np.pi * sigma ** 3 / (3.0 * dgv * dgv)
                    Z = VAT / (2.0 * np.pi * rstar * rstar) * np.sqrt(sigma / (KB * T))
                    beta = 4.0 * np.pi * rstar * rstar * D * x / a ** 4
                    arg = dGs / (KB * T)
                    if arg < 200.0:
                        J = Nsites * (1.0 - fv) * Z * beta * np.exp(-arg)
                    rn = 1.05 * rstar
                    if rn < rlo:
                        rn = rlo
                    ib = 0
                    while ib < nb - 1 and edges[ib + 1] < rn:
                        ib += 1
            # interface velocities at bin edges
            dt = min(tend - t, 1.2 * dtp)
            dfdt = 0.0
            for k in range(nb + 1):
                re = edges[k]
                xr = xe * np.exp(gt / re)
                if xr > 0.9 * XP:
                    xr = 0.9 * XP
                v = D / re * (x - xr) / (XP - xr)
                # upwind flux of number across edge k (from bin k-1 to k if v>0)
                if v > 0.0:
                    flux[k] = v * (n[k - 1] / dr[k - 1] if k > 0 else 0.0)
                    if k > 0 and n[k - 1] * vol[k - 1] > 1e-12:
                        dt = min(dt, cfl * dr[k - 1] / v)
                else:
                    flux[k] = v * (n[k] / dr[k] if k < nb else 0.0)
                    if k < nb and n[k] * vol[k] > 1e-12:
                        dt = min(dt, cfl * dr[k] / (-v))
                # growth contribution to df/dt (approx via edge flux of volume)
                if k > 0 and k < nb:
                    pass
            # df/dt from growth: sum over bins n_i * 4 pi r^2 v(r_i)
            for i in range(nb):
                if n[i] > 0.0:
                    xr = xe * np.exp(gt / rc[i])
                    if xr > 0.9 * XP:
                        xr = 0.9 * XP
                    v = D / rc[i] * (x - xr) / (XP - xr)
                    dfdt += n[i] * 4.0 * np.pi * rc[i] ** 2 * v
            dfdt += J * vol[ib] if ib >= 0 else 0.0
            dxdt = -(XP - x) * dfdt / (1.0 - fv)
            if dxdt != 0.0:
                lim = xtol * max(abs(x - xe), 1e-6 * x0) / abs(dxdt)
                if lim < dt:
                    dt = lim
            if dt < 1e-6:
                dt = 1e-6
            if t + dt > tend:
                dt = tend - t
            dtp = dt
            # update
            for i in range(nb):
                n[i] += dt * (flux[i] - flux[i + 1])
                if n[i] < 0.0 or n[i] * vol[i] < 1e-16:
                    n[i] = 0.0
            if ib >= 0:
                n[ib] += J * dt
            t += dt
        fv = 0.0
        Nv = 0.0
        sr = 0.0
        for i in range(nb):
            fv += n[i] * vol[i]
            Nv += n[i]
            sr += n[i] * rc[i]
        res[s, 0] = fv
        res[s, 1] = sr / Nv if Nv > 0 else 0.0
        res[s, 2] = Nv
        res[s, 3] = (x0 - XP * fv) / (1.0 - fv)
    return res


# ----------------------------------------------------------------------------------
SCHED = {  # ageing schedules (720 C hours, 620 C hours) -> segments
    'L1': [(720, 4)], 'L2': [(720, 8)],
    'L3': [(720, 8), (620, 1)], 'L4': [(720, 8), (620, 2)],
    'L5': [(720, 8), (620, 4)], 'L6': [(720, 8), (620, 8)],
}


def chain_states(p, dT=0.0, x0=None, sites_mult=1.0, nb=300):
    """Run the sequential-withdrawal chain once: 720/4, 720/8, then 620 for 1,2,4,8 h.
    Because coupons share history until withdrawal, one chain gives all six states.
    Returns array (6, 4): f, rmean, Nv, x at L1..L6-equivalent points."""
    x0 = p['x0'] if x0 is None else x0
    T1 = 720 + 273.15 + dT
    T2 = 620 + 273.15 + dT
    temps = np.array([T1, T1, T2, T2, T2, T2])
    durs = np.array([4, 4, 1, 1, 2, 4]) * 3600.0
    xeq720 = p['xeq720']
    H = p['H']
    return run_segments(x0, temps, durs, p['D720'], p['Q'] * 1e3, p['sigma'], xeq720, H,
                        p['N0'] * sites_mult, 0.4, 0.01, nb)


def iso_states(p, T_C, nb=300):
    """Isothermal hold at T_C, states after 0.5, 0.75, 1 and 2 h (JMRT 2023 direct-ageing times)."""
    temps = np.full(4, T_C + 273.15)
    durs = np.array([0.5, 0.25, 0.25, 1.0]) * 3600.0
    return run_segments(p['x0'], temps, durs, p['D720'], p['Q'] * 1e3, p['sigma'], p['xeq720'], p['H'],
                        p['N0'], 0.4, 0.01, nb)


def derived(theta):
    """Map sampled parameters to model inputs.  theta keys:
    logD720, Q (kJ/mol), sigma (J/m2), feq720, Tsolv (C), logN0, x0."""
    x0 = theta['x0']
    feq = theta['feq720']
    xeq720 = (x0 - XP * feq) / (1 - feq)
    xeq720 = max(xeq720, 1e-5)
    Ts = theta['Tsolv'] + 273.15
    H = R * np.log(x0 / xeq720) / (1 / T720 - 1 / Ts)
    return dict(x0=x0, xeq720=xeq720, H=H, D720=10.0 ** theta['logD720'], Q=theta['Q'],
                sigma=theta['sigma'], N0=10.0 ** theta['logN0'])


def strength_HV(f, r, K_HV, rc):
    """Deschamps-Brechet-type precipitate contribution in HV units, shearing/bypass transition
    at rc [ASSUMPTION: harmonic transition]."""
    f = np.maximum(f, 0)
    r = np.maximum(r, 1e-12)
    shear = np.sqrt(r / rc)
    bypass = rc / r
    g = 1.0 / (1.0 / shear + 1.0 / bypass)  # smooth min
    return K_HV * np.sqrt(f) * 2.0 * g      # x2 so that peak of g is ~1 at r = rc
