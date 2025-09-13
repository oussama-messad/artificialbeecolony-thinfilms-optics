#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Artificial Bee Colony-based extraction of thin-film thickness and optical constants (n, k, alpha)
from a transmittance spectrum with interference fringes, following:
- Cauchy dispersion for n and k.
- ABC optimization algorithm to fit parameters in the fringes region.
- Swanepoel envelope method in the strong absorption region to compute alpha.
- k from alpha via alpha = 4*pi*k/lambda.

Author: Oussama MESSAD
License: MIT
"""

import argparse
import json
import os
from dataclasses import dataclass, asdict
from typing import Tuple, Dict, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import argrelextrema
from scipy.interpolate import UnivariateSpline
from scipy.ndimage import gaussian_filter1d


# ------------- Physics & models ------------- #

def cauchy_nk(lam_nm: np.ndarray, A1: float, B1: float, A2: float, B2: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cauchy dispersion:
      n(λ) = A1 + B1/λ^2
      k(λ) = A2 + B2/λ^2
    λ in nm. Returns n, k.
    """
    lam2 = np.clip(lam_nm, 1e-9, None)**2
    n = A1 + B1 / lam2
    k = A2 + B2 / lam2
    n = np.maximum(n, 1.0)
    k = np.maximum(k, 0.0)
    return n, k


def alpha_from_k(k: np.ndarray, lam_nm: np.ndarray) -> np.ndarray:
    """
    alpha [cm^-1] from k using alpha = 4*pi*k/lambda, with lambda in cm.
    lambda[nm] -> lambda[cm] = lambda[nm] * 1e-7
    """
    lam_cm = lam_nm * 1e-7
    return 4.0 * np.pi * k / np.clip(lam_cm, 1e-30, None)


def k_from_alpha(alpha_cm1: np.ndarray, lam_nm: np.ndarray) -> np.ndarray:
    lam_cm = lam_nm * 1e-7
    return alpha_cm1 * lam_cm / (4.0 * np.pi)


def thinfilm_transmittance(lam_nm: np.ndarray, ns: float, n: np.ndarray, k: np.ndarray, d_nm: float) -> np.ndarray:
    """
    Normal-incidence single-layer transmittance (air | film | substrate) via characteristic matrices.
    """
    n0 = 1.0
    lam = lam_nm
    d = d_nm

    # Complex propagation in the film
    beta = 2.0 * np.pi * (n + 1j * k) * d / np.clip(lam, 1e-30, None)
    cosb = np.cos(beta)
    sinb = np.sin(beta)
    eta = n + 1j * k

    M11 = cosb
    M12 = 1j * sinb / np.clip(eta, 1e-30, None)
    M21 = 1j * eta * sinb
    M22 = cosb

    num = 2.0 * n0
    denom = n0 * M11 + n0 * ns * M12 + M21 + ns * M22
    tt = (ns / n0) * np.abs(num / np.clip(denom, 1e-30, None))**2
    T = np.clip(np.real(tt), 0.0, 1.2)
    return T


# ------------- Swanepoel envelopes (strong absorption) ------------- #

def smooth_series(y: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    return gaussian_filter1d(y, sigma=sigma)


def local_envelopes(lam_nm: np.ndarray, T: np.ndarray, smooth_sigma: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate upper (TM) and lower (Tm) envelopes from local maxima/minima with spline fits.
    """
    y = smooth_series(T, sigma=smooth_sigma)
    imax = argrelextrema(y, np.greater_equal, order=5)[0]
    imin = argrelextrema(y, np.less_equal, order=5)[0]

    if len(imax) < 3:
        imax = np.r_[0, imax, len(y) - 1]
    if len(imin) < 3:
        imin = np.r_[0, imin, len(y) - 1]

    imax = np.unique(np.clip(imax, 0, len(y) - 1))
    imin = np.unique(np.clip(imin, 0, len(y) - 1))

    try:
        smax = UnivariateSpline(lam_nm[imax], y[imax], s=0.002 * len(imax))
    except Exception:
        smax = UnivariateSpline(lam_nm[imax], y[imax], s=0)
    try:
        smin = UnivariateSpline(lam_nm[imin], y[imin], s=0.002 * len(imin))
    except Exception:
        smin = UnivariateSpline(lam_nm[imin], y[imin], s=0)

    TM = np.clip(smax(lam_nm), 1e-6, 2.0)
    Tm = np.clip(smin(lam_nm), 1e-6, 2.0)
    TM = np.maximum(TM, Tm + 1e-6)
    return TM, Tm


def swanepoel_alpha(lam_nm: np.ndarray, T: np.ndarray, ns: float, n_lambda: np.ndarray, d_nm: float) -> np.ndarray:
    """
    Compute alpha(λ) in the strong absorption region from envelopes.
    Uses a robust quadratic inversion of an averaged Airy form.
    """
    TM, Tm = local_envelopes(lam_nm, T, smooth_sigma=2.0)
    Ta = np.sqrt(np.clip(TM * Tm, 1e-12, None))

    n = np.maximum(n_lambda, 1.0)
    s = ns

    A = 16.0 * s * (n**2)
    Bp = ((n + 1) ** 2) * ((s + 1) ** 2)
    Dp = ((n - 1) ** 2) * ((s - 1) ** 2)

    Tavg = np.clip(Ta, 1e-8, 0.999999)

    # Solve: Tavg*(Bp + Dp*x^2) = A*x  ->  (Tavg*Dp) x^2 - A x + Tavg*Bp = 0
    a2 = Tavg * Dp
    b2 = -A
    c2 = Tavg * Bp
    disc = np.maximum(b2**2 - 4 * a2 * c2, 0.0)
    x_pos = np.where(
        a2 > 0,
        np.clip((-b2 - np.sqrt(disc)) / (2 * a2), 1e-20, 1.0),
        np.clip(c2 / np.maximum(A, 1e-30), 1e-20, 1.0)
    )

    d_cm = d_nm * 1e-7
    alpha_cm1 = -np.log(np.clip(x_pos, 1e-20, 1.0)) / np.clip(d_cm, 1e-30, None)
    return alpha_cm1


# ------------- ABC optimization algorithm ------------- #

@dataclass
class ABCParams:
    SN: int = 80          # number of employed bees
    LN: int = 80          # number of onlooker bees
    MNC: int = 1500       # max cycles
    limit: int = 400      # scout limit
    seed: Optional[int] = 42


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    e = np.ravel(y_true) - np.ravel(y_pred)
    return float(np.sqrt(np.mean(e * e)))


def abc_optimize(objective, bounds: np.ndarray, abc: ABCParams, args=()) -> Tuple[np.ndarray, float]:
    """
    Artificial Bee Colony optimizer over bounded box.
    bounds: array shape (D,2) of (min, max)
    objective(theta, *args) -> scalar cost
    Returns best_theta, best_cost
    """
    rng = np.random.default_rng(abc.seed)
    D = bounds.shape[0]
    SN = abc.SN
    LN = abc.LN
    MNC = abc.MNC
    limit = abc.limit

    def rand_in_bounds(n):
        lo = bounds[:, 0][None, :]
        hi = bounds[:, 1][None, :]
        return lo + rng.random((n, D)) * (hi - lo)

    # Initialize
    X = rand_in_bounds(SN)
    F = np.array([objective(x, *args) for x in X])
    trial = np.zeros(SN, dtype=int)

    best_idx = int(np.argmin(F))
    best_x = X[best_idx].copy()
    best_f = float(F[best_idx])

    def neighbor(xi, i_idx):
        v = xi.copy()
        j = rng.integers(0, D)
        k = rng.integers(0, SN - 1)
        if k >= i_idx:
            k += 1  # ensure k != i_idx
        phi = rng.uniform(-1, 1)
        v[j] = xi[j] + phi * (xi[j] - X[k, j])
        v = np.minimum(np.maximum(v, bounds[:, 0]), bounds[:, 1])
        return v

    for _ in range(MNC):
        # Employed
        for i in range(SN):
            v = neighbor(X[i], i)
            fv = objective(v, *args)
            if fv < F[i]:
                X[i], F[i] = v, fv
                trial[i] = 0
            else:
                trial[i] += 1

        # Onlookers
        fit = 1.0 / (1.0 + F - np.min(F) + 1e-12)
        prob = fit / np.sum(fit)
        for _ in range(LN):
            i = rng.choice(np.arange(SN), p=prob)
            v = neighbor(X[i], i)
            fv = objective(v, *args)
            if fv < F[i]:
                X[i], F[i] = v, fv
                trial[i] = 0
            else:
                trial[i] += 1

        # Scouts
        for i in range(SN):
            if trial[i] >= limit:
                X[i] = rand_in_bounds(1)[0]
                F[i] = objective(X[i], *args)
                trial[i] = 0

        # Best
        idx = int(np.argmin(F))
        if F[idx] < best_f:
            best_f = float(F[idx])
            best_x = X[idx].copy()

    return best_x, best_f


# ------------- Fitting ------------- #

@dataclass
class FitResult:
    A1: float
    B1: float
    A2: float
    B2: float
    d_nm: float
    rmse: float


def transmittance_model_from_params(lam_nm: np.ndarray, ns: float, theta: np.ndarray) -> np.ndarray:
    A1, B1, A2, B2, d_nm = theta
    n, k = cauchy_nk(lam_nm, A1, B1, A2, B2)
    return thinfilm_transmittance(lam_nm, ns, n, k, d_nm)


def fit_fringe_region(lam_nm: np.ndarray, T_meas: np.ndarray, ns: float,
                      bounds: Dict[str, Tuple[float, float]],
                      abc_params: ABCParams) -> FitResult:
    """
    Fit [A1, B1, A2, B2, d_nm] in the interference-fringe region using ABC.
    """
    keys = ["A1", "B1", "A2", "B2", "d_nm"]
    B = np.array([[bounds[k][0], bounds[k][1]] for k in keys], dtype=float)

    def objective(theta, lam, Texp, ns_):
        Tcalc = transmittance_model_from_params(lam, ns_, theta)
        return rmse(Texp, Tcalc)

    best_theta, best_cost = abc_optimize(objective, B, abc_params, args=(lam_nm, T_meas, ns))
    return FitResult(A1=best_theta[0], B1=best_theta[1], A2=best_theta[2], B2=best_theta[3],
                     d_nm=best_theta[4], rmse=best_cost)


# ------------- Plotting ------------- #

def read_csv(csv_path: str) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    wl_col = None
    for c in df.columns:
        if 'wave' in c.lower():
            wl_col = c
            break
    if wl_col is None:
        wl_col = df.columns[0]
    T_col = None
    for c in df.columns:
        cl = c.lower()
        if 'trans' in cl or cl == 't':
            T_col = c
            break
    if T_col is None:
        T_col = df.columns[1]

    lam = df[wl_col].to_numpy(dtype=float)
    T = df[T_col].to_numpy(dtype=float)
    if np.nanmax(T) > 1.5:
        T = T / 100.0
    T = np.clip(T, 0.0, 1.2)
    return lam, T


def save_json(path: str, data: dict):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)


def ensure_outdir(out_dir: str):
    os.makedirs(out_dir, exist_ok=True)


def plot_results(out_dir: str,
                 lam_nm: np.ndarray,
                 T_meas: np.ndarray,
                 T_fit: np.ndarray,
                 n_full: np.ndarray,
                 alpha_full: np.ndarray,
                 k_full: np.ndarray,
                 strong_mask: np.ndarray):
    plt.figure(figsize=(8, 5))
    plt.plot(lam_nm, 100 * T_meas, label='Measured', lw=1.6)
    plt.plot(lam_nm, 100 * T_fit, label='Fitted', lw=1.6)
    if strong_mask is not None and strong_mask.any():
        plt.axvspan(lam_nm[strong_mask].min(), lam_nm[strong_mask].max(), color='red', alpha=0.08, label='Strong absorption')
    plt.xlabel('Wavelength (nm)')
    plt.ylabel('Transmittance (%)')
    plt.title('Transmittance: measured vs fitted')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'transmittance_fit.png'), dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(lam_nm, n_full, lw=1.6)
    plt.xlabel('Wavelength (nm)')
    plt.ylabel('Refractive index n')
    plt.title('Refractive index (Cauchy)')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'n_lambda.png'), dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(lam_nm, alpha_full, lw=1.6)
    if strong_mask is not None and strong_mask.any():
        plt.axvspan(lam_nm[strong_mask].min(), lam_nm[strong_mask].max(), color='red', alpha=0.08)
    plt.xlabel('Wavelength (nm)')
    plt.ylabel('Absorption coefficient α (cm⁻1)')
    plt.title('Absorption coefficient α(λ)')
    plt.yscale('log')
    plt.grid(alpha=0.3, which='both')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'alpha_lambda.png'), dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(lam_nm, k_full, lw=1.6)
    if strong_mask is not None and strong_mask.any():
        plt.axvspan(lam_nm[strong_mask].min(), lam_nm[strong_mask].max(), color='red', alpha=0.08)
    plt.xlabel('Wavelength (nm)')
    plt.ylabel('Extinction coefficient k')
    plt.title('Extinction coefficient k(λ)')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'k_lambda.png'), dpi=200)
    plt.close()


def run_fit(args):
    ensure_outdir(args.out)
    lam, T = read_csv(args.csv)

    fringes_mask = (lam >= args.fringes[0]) & (lam <= args.fringes[1])
    strong_mask = (lam >= args.strong[0]) & (lam <= args.strong[1])

    if fringes_mask.sum() < 20:
        raise ValueError("Insufficient points in fringes region.")
    if strong_mask.sum() < 10:
        print("Warning: few points in strong absorption region; envelope method may be unstable.")

    lam_frg = lam[fringes_mask]
    T_frg = T[fringes_mask]

    bounds = {
        "A1": (args.A1_min, args.A1_max),
        "B1": (args.B1_min, args.B1_max),
        "A2": (args.A2_min, args.A2_max),
        "B2": (args.B2_min, args.B2_max),
        "d_nm": (args.dmin, args.dmax)
    }

    abc_params = ABCParams(SN=args.SN, LN=args.LN, MNC=args.MNC, limit=args.limit, seed=args.seed)

    fitres = fit_fringe_region(lam_frg, T_frg, args.ns, bounds, abc_params)

    n_full, k_cauchy_full = cauchy_nk(lam, fitres.A1, fitres.B1, fitres.A2, fitres.B2)

    alpha_strong = swanepoel_alpha(lam[strong_mask], T[strong_mask], args.ns, n_full[strong_mask], fitres.d_nm)
    k_strong = k_from_alpha(alpha_strong, lam[strong_mask])

    k_full = k_cauchy_full.copy()
    k_full[strong_mask] = k_strong
    k_full = smooth_series(k_full, sigma=1.0)

    alpha_full = alpha_from_k(k_full, lam)
    T_fit = thinfilm_transmittance(lam, args.ns, n_full, k_full, fitres.d_nm)

    out = {
        "fit": asdict(fitres),
        "ns": args.ns,
        "regions": {
            "fringes_nm": [float(args.fringes[0]), float(args.fringes[1])],
            "strong_nm": [float(args.strong[0]), float(args.strong[1])]
        }
    }
    save_json(os.path.join(args.out, 'results.json'), out)

    out_df = pd.DataFrame({
        "wavelength_nm": lam,
        "T_meas": T,
        "T_fit": T_fit,
        "n": n_full,
        "alpha_cm^-1": alpha_full,
        "k": k_full,
        "region": np.where(strong_mask, "strong", np.where(fringes_mask, "fringes", "other"))
    })
    out_df.to_csv(os.path.join(args.out, 'extracted_spectra.csv'), index=False)

    plot_results(args.out, lam, T, T_fit, n_full, alpha_full, k_full, strong_mask)

    print("Done. Results saved to:", args.out)
    print(json.dumps(out, indent=2))


def simulate_spectrum(args):
    ensure_outdir(args.out)
    lam = np.linspace(args.lam[0], args.lam[1], int(args.lam[2]))
    n_true, k_true = cauchy_nk(lam, args.A1, args.B1, args.A2, args.B2)
    T_true = thinfilm_transmittance(lam, args.ns, n_true, k_true, args.d_nm)
    rng = np.random.default_rng(args.seed)
    noise = rng.normal(0, args.noise, size=T_true.shape)
    T_meas = np.clip(T_true + noise, 0.0, 1.2)

    df = pd.DataFrame({"wavelength_nm": lam, "transmittance": T_meas})
    sim_csv = os.path.join(args.out, "simulated.csv")
    df.to_csv(sim_csv, index=False)
    print("Simulated data saved:", sim_csv)

    class FitArgs:
        csv = sim_csv
        ns = args.ns
        fringes = args.fringes
        strong = args.strong
        out = args.out
        SN = args.SN
        LN = args.LN
        MNC = args.MNC
        limit = args.limit
        seed = args.seed
        A1_min, A1_max = args.A1_min, args.A1_max
        B1_min, B1_max = args.B1_min, args.B1_max
        A2_min, A2_max = args.A2_min, args.A2_max
        B2_min, B2_max = args.B2_min, args.B2_max
        dmin, dmax = args.dmin, args.dmax

    run_fit(FitArgs)


def build_parser():
    p = argparse.ArgumentParser(description="ABC-based optical constants and thickness extraction from transmittance spectra")
    sub = p.add_subparsers(dest='cmd', required=True)

    def add_common_bounds(sp):
        sp.add_argument('--A1-min', type=float, default=1.0)
        sp.add_argument('--A1-max', type=float, default=10.0)
        sp.add_argument('--B1-min', type=float, default=1e3)
        sp.add_argument('--B1-max', type=float, default=1e6)
        sp.add_argument('--A2-min', type=float, default=1e-8)
        sp.add_argument('--A2-max', type=float, default=1e-4)
        sp.add_argument('--B2-min', type=float, default=1e2)
        sp.add_argument('--B2-max', type=float, default=1e5)
        sp.add_argument('--dmin', type=float, default=50.0, help='min thickness (nm)')
        sp.add_argument('--dmax', type=float, default=1000.0, help='max thickness (nm)')
        sp.add_argument('--SN', type=int, default=80)
        sp.add_argument('--LN', type=int, default=80)
        sp.add_argument('--MNC', type=int, default=1500)
        sp.add_argument('--limit', type=int, default=400)
        sp.add_argument('--seed', type=int, default=42)

    sp_fit = sub.add_parser('fit', help='Fit experimental spectrum')
    sp_fit.add_argument('--csv', type=str, required=True, help='CSV with wavelength_nm and transmittance')
    sp_fit.add_argument('--ns', type=float, required=True, help='Substrate refractive index')
    sp_fit.add_argument('--fringes', type=float, nargs=2, required=True, metavar=('Lmin', 'Lmax'), help='Fringes region (nm)')
    sp_fit.add_argument('--strong', type=float, nargs=2, required=True, metavar=('Lmin', 'Lmax'), help='Strong absorption region (nm)')
    sp_fit.add_argument('--out', type=str, required=True, help='Output directory')
    add_common_bounds(sp_fit)

    sp_sim = sub.add_parser('simulate', help='Simulate a spectrum then fit it')
    sp_sim.add_argument('--ns', type=float, required=True)
    sp_sim.add_argument('--A1', type=float, required=True)
    sp_sim.add_argument('--B1', type=float, required=True)
    sp_sim.add_argument('--A2', type=float, required=True)
    sp_sim.add_argument('--B2', type=float, required=True)
    sp_sim.add_argument('--d-nm', type=float, required=True, dest='d_nm')
    sp_sim.add_argument('--lam', type=float, nargs=3, required=True, metavar=('Lmin', 'Lmax', 'Npts'))
    sp_sim.add_argument('--noise', type=float, default=0.0, help='Gaussian noise std (fractional)')
    sp_sim.add_argument('--fringes', type=float, nargs=2, required=True)
    sp_sim.add_argument('--strong', type=float, nargs=2, required=True)
    sp_sim.add_argument('--out', type=str, required=True)
    add_common_bounds(sp_sim)

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd == 'fit':
        run_fit(args)
    elif args.cmd == 'simulate':
        simulate_spectrum(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    import sys
    if len(sys.argv) == 1:
        print("=== Interactive mode (Spyder) ===")
        mode = input("Choose mode [fit/simulate]: ").strip().lower()
        if mode == 'fit':
            csv = input("CSV file path: ").strip()
            ns = float(input("Substrate refractive index ns: "))
            fringes = tuple(map(float, input("Fringes region in nm (min max): ").split()))
            strong = tuple(map(float, input("Strong absorption region in nm (min max): ").split()))
            out = input("Output directory, name the output file: ").strip()
            sys.argv = [sys.argv[0], 'fit',
                        '--csv', csv,
                        '--ns', str(ns),
                        '--fringes', str(fringes[0]), str(fringes[1]),
                        '--strong', str(strong[0]), str(strong[1]),
                        '--out', out]
        elif mode == 'simulate':
            ns = float(input("Substrate refractive index ns: "))
            A1 = float(input("A1: "))
            B1 = float(input("B1: "))
            A2 = float(input("A2: "))
            B2 = float(input("B2: "))
            d_nm = float(input("Film thickness in nm: "))
            lam_min, lam_max, lam_pts = map(float, input("Lambda range (min max Npts): ").split())
            noise = float(input("Noise level (fractional, e.g. 0.005 for real-world simulation, 0.0 for ideal simulation): "))
            fringes = tuple(map(float, input("Fringes region in nm (min max): ").split()))
            strong = tuple(map(float, input("Strong absorption region in nm (min max): ").split()))
            out = input("Output directory, name the output file: ").strip()
            sys.argv = [sys.argv[0], 'simulate',
                        '--ns', str(ns),
                        '--A1', str(A1), '--B1', str(B1),
                        '--A2', str(A2), '--B2', str(B2),
                        '--d-nm', str(d_nm),
                        '--lam', str(lam_min), str(lam_max), str(int(lam_pts)),
                        '--noise', str(noise),
                        '--fringes', str(fringes[0]), str(fringes[1]),
                        '--strong', str(strong[0]), str(strong[1]),
                        '--out', out]
        else:
            print("Invalid mode. Exiting.")
            sys.exit(1)
    main()

