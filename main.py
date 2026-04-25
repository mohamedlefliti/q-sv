"""
Quantum Measurement Selection via SPVT Double-Threshold Algorithm
=================================================================
Full simulation: Bell states, MCOP (closed-form + numerical), seven
measurement bases, double-threshold algorithm with fallback tracking,
baseline comparisons, and publication-quality plots.

Based on the paper:
  "Quantum Measurement Selection as a Secretary Problem Variant:
   A Double-Threshold Algorithm for Entangled States"

Usage:
    python quantum_spvt.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MultipleLocator
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

# ─────────────────────────────────────────────────────────────
# 1. QUANTUM STATE UTILITIES
# ─────────────────────────────────────────────────────────────

def bell_state_rho(lam: float) -> np.ndarray:
    """
    Noisy Bell state:
        rho(lambda) = lambda |Phi+><Phi+| + (1-lambda) I/4

    Args:
        lam: entanglement strength in [0, 1]

    Returns:
        4x4 density matrix (complex128)
    """
    phi = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)   # |Phi+>
    pure = np.outer(phi, phi.conj())                             # |Phi+><Phi+|
    return lam * pure + (1 - lam) * np.eye(4, dtype=complex) / 4


def is_valid_density_matrix(rho: np.ndarray, tol: float = 1e-10) -> bool:
    """Verify: Hermitian, trace=1, positive semidefinite."""
    if not np.allclose(rho, rho.conj().T, atol=tol):
        return False
    if not np.isclose(np.trace(rho).real, 1.0, atol=tol):
        return False
    eigvals = np.linalg.eigvalsh(rho)
    return bool(np.all(eigvals >= -tol))


# ─────────────────────────────────────────────────────────────
# 2. MEASUREMENT BASES
# ─────────────────────────────────────────────────────────────

def _normalize(M: np.ndarray) -> np.ndarray:
    """Normalize a matrix so ||M||_F = 1 (for non-unitary combos)."""
    norm = np.linalg.norm(M, ord='fro')
    return M / norm if norm > 0 else M


# All 7 single-qubit measurement operators
BASES: Dict[str, np.ndarray] = {
    "Z":   np.array([[1, 0], [0, -1]], dtype=complex),
    "X":   np.array([[0, 1], [1,  0]], dtype=complex),
    "Y":   np.array([[0, -1j], [1j, 0]], dtype=complex),
    "H":   np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2),
    "S":   np.array([[1, 0], [0, 1j]], dtype=complex),
    "X+Z": _normalize(np.array([[1, 1], [1, -1]], dtype=complex)),   # (X+Z)/||X+Z||
    "X-Y": _normalize(np.array([[0, 1+1j], [1-1j, 0]], dtype=complex)),  # (X-Y)/||X-Y||
}

BASE_NAMES = list(BASES.keys())
N_BASES = len(BASE_NAMES)


def alpha(M: np.ndarray) -> float:
    """
    Compute alpha(M) = max_{k,b} |v_k(b)|^2
    where v_k are eigenvectors of M.

    This is the key parameter in the closed-form MCOP formula
    (Proposition 1 of the paper).
    """
    _, vecs = np.linalg.eigh(M)
    return float(np.max(np.abs(vecs)**2))


# Pre-compute alpha for each basis
ALPHA: Dict[str, float] = {name: alpha(M) for name, M in BASES.items()}


# ─────────────────────────────────────────────────────────────
# 3. MCOP COMPUTATION
# ─────────────────────────────────────────────────────────────

def mcop_formula(lam: float, basis_name: str) -> float:
    """
    Closed-form MCOP via Proposition 1:
        MCOP(rho(lambda), M⊗I) = (lambda/2) * alpha(M) + (1-lambda)/4

    Args:
        lam: entanglement strength
        basis_name: key in BASES dict

    Returns:
        MCOP value in [0.25, 0.5]
    """
    a = ALPHA[basis_name]
    return lam / 2 * a + (1 - lam) / 4


def mcop_numerical(rho: np.ndarray, M_single: np.ndarray) -> float:
    """
    Numerical MCOP for M⊗I measurement on rho.
    Used for verification against the closed-form formula.

    Args:
        rho: 4x4 density matrix
        M_single: 2x2 single-qubit observable

    Returns:
        MCOP value
    """
    _, vecs = np.linalg.eigh(M_single)
    probs = []
    for v in vecs.T:
        for b in [np.array([1, 0]), np.array([0, 1])]:
            psi = np.kron(v, b)
            p = float(np.real(psi.conj() @ rho @ psi))
            probs.append(max(p, 0.0))  # clip numerical noise
    return max(probs)


def verify_formula(lam_values: List[float], tol: float = 1e-10) -> bool:
    """
    Verify that closed-form and numerical MCOP agree for all
    bases and entanglement strengths.

    Returns:
        True if all values agree within tol
    """
    all_ok = True
    for lam in lam_values:
        rho = bell_state_rho(lam)
        for name, M in BASES.items():
            cf = mcop_formula(lam, name)
            num = mcop_numerical(rho, M)
            if abs(cf - num) > tol:
                print(f"  MISMATCH: lambda={lam}, basis={name}: "
                      f"formula={cf:.8f}, numerical={num:.8f}")
                all_ok = False
    return all_ok


def get_all_mcops(lam: float) -> Dict[str, float]:
    """Return MCOP for each basis at entanglement strength lam."""
    return {name: mcop_formula(lam, name) for name in BASE_NAMES}


# ─────────────────────────────────────────────────────────────
# 4. DOUBLE-THRESHOLD ALGORITHM
# ─────────────────────────────────────────────────────────────

@dataclass
class TrialResult:
    """Result of a single algorithm trial."""
    selected_basis: str
    selected_mcop: float
    optimal_mcop: float
    is_fallback: bool
    arrival_times: Dict[str, float]
    competitive_ratio: float = field(init=False)

    def __post_init__(self):
        self.competitive_ratio = (self.optimal_mcop / self.selected_mcop
                                  if self.selected_mcop > 0 else float('inf'))


def double_threshold_trial(
    lam: float,
    t1: float = 0.296151,
    t2: float = 0.805018,
    rng: Optional[np.random.Generator] = None,
) -> TrialResult:
    """
    Run one trial of the Quantum Double-Threshold Algorithm.

    Args:
        lam:    entanglement strength
        t1:     first threshold (accept best-so-far after t1)
        t2:     second threshold (accept second-best-so-far after t2)
        rng:    numpy random generator (for reproducibility)

    Returns:
        TrialResult with full accounting
    """
    if rng is None:
        rng = np.random.default_rng()

    mcops = get_all_mcops(lam)
    opt_mcop = max(mcops.values())

    # Random arrival times
    arrival_times = {name: float(rng.uniform(0, 1)) for name in BASE_NAMES}
    sorted_bases = sorted(BASE_NAMES, key=lambda n: arrival_times[n])

    best = -np.inf
    second_best = -np.inf
    selected: Optional[str] = None

    for name in sorted_bases:
        t = arrival_times[name]
        m = mcops[name]

        # Condition (a): best-so-far after t1
        if t >= t1 and m >= best and best > -np.inf:
            selected = name
            break

        # Condition (b): second-best-so-far after t2
        if t >= t2 and m >= second_best and m < best:
            selected = name
            break

        # Update running statistics
        if m > best:
            second_best = best
            best = m
        elif m > second_best:
            second_best = m

    is_fallback = selected is None
    if is_fallback:
        # Fallback: select globally best seen
        selected = max(mcops, key=lambda n: mcops[n])

    return TrialResult(
        selected_basis=selected,
        selected_mcop=mcops[selected],
        optimal_mcop=opt_mcop,
        is_fallback=is_fallback,
        arrival_times=arrival_times,
    )


# ─────────────────────────────────────────────────────────────
# 5. BASELINE ALGORITHMS
# ─────────────────────────────────────────────────────────────

def random_selection(lam: float, rng: np.random.Generator) -> float:
    """Select a uniformly random measurement basis."""
    mcops = get_all_mcops(lam)
    name = rng.choice(BASE_NAMES)
    return mcops[name]


def classical_secretary(lam: float, rng: np.random.Generator) -> float:
    """
    Classical secretary: reject first floor(n/e) bases,
    then accept the next basis better than all previous.
    """
    mcops = get_all_mcops(lam)
    n = N_BASES
    cutoff = max(1, int(n / np.e))
    order = rng.permutation(BASE_NAMES)

    if cutoff >= n:
        return mcops[order[-1]]

    threshold = max(mcops[name] for name in order[:cutoff])
    for name in order[cutoff:]:
        if mcops[name] > threshold:
            return mcops[name]
    return mcops[order[-1]]  # fallback


def sqrt_strategy(lam: float, rng: np.random.Generator) -> float:
    """
    Sqrt strategy: reject first floor(sqrt(n)) bases,
    then accept the best so far.
    """
    mcops = get_all_mcops(lam)
    n = N_BASES
    cutoff = max(1, int(np.sqrt(n)))
    order = rng.permutation(BASE_NAMES)

    if cutoff >= n:
        return mcops[order[-1]]

    threshold = max(mcops[name] for name in order[:cutoff])
    for name in order[cutoff:]:
        if mcops[name] >= threshold:
            return mcops[name]
    return mcops[order[-1]]


# ─────────────────────────────────────────────────────────────
# 6. FULL SIMULATION
# ─────────────────────────────────────────────────────────────

@dataclass
class SimulationResult:
    """Aggregated results over N trials for one lambda."""
    lam: float
    n_trials: int
    algo_mcop_mean: float
    algo_mcop_std: float
    opt_mcop: float
    competitive_ratio_mean: float
    competitive_ratio_std: float
    fallback_rate: float
    classical_sec_mean: float
    sqrt_mean: float
    random_mean: float
    basis_selection_counts: Dict[str, int]


def run_simulation(
    lam_values: List[float],
    n_trials: int = 1000,
    t1: float = 0.296151,
    t2: float = 0.805018,
    seed: int = 42,
) -> List[SimulationResult]:
    """
    Run full simulation for all lambda values.

    Args:
        lam_values: list of entanglement strengths
        n_trials:   number of independent trials per lambda
        t1, t2:     double-threshold parameters
        seed:       random seed for reproducibility

    Returns:
        List of SimulationResult (one per lambda)
    """
    rng = np.random.default_rng(seed)
    results = []

    print(f"\n{'='*65}")
    print(f"  Quantum SPVT Simulation  |  {n_trials} trials per lambda")
    print(f"  Thresholds: t1={t1:.6f}, t2={t2:.6f}")
    print(f"{'='*65}")
    print(f"  {'λ':>5}  {'Algo':>7}  {'Opt':>7}  {'Ratio':>7}  "
          f"{'FallbackPct':>11}  {'ClassSec':>8}  {'Sqrt':>7}  {'Random':>7}")
    print(f"  {'-'*63}")

    for lam in lam_values:
        algo_mcops, fallback_flags = [], []
        class_mcops, sqrt_mcops, rand_mcops = [], [], []
        basis_counts = {name: 0 for name in BASE_NAMES}

        for _ in range(n_trials):
            r = double_threshold_trial(lam, t1, t2, rng)
            algo_mcops.append(r.selected_mcop)
            fallback_flags.append(r.is_fallback)
            basis_counts[r.selected_basis] += 1

            class_mcops.append(classical_secretary(lam, rng))
            sqrt_mcops.append(sqrt_strategy(lam, rng))
            rand_mcops.append(random_selection(lam, rng))

        opt = max(get_all_mcops(lam).values())
        ratios = [opt / m for m in algo_mcops]
        fb_rate = sum(fallback_flags) / n_trials

        sr = SimulationResult(
            lam=lam,
            n_trials=n_trials,
            algo_mcop_mean=float(np.mean(algo_mcops)),
            algo_mcop_std=float(np.std(algo_mcops)),
            opt_mcop=opt,
            competitive_ratio_mean=float(np.mean(ratios)),
            competitive_ratio_std=float(np.std(ratios)),
            fallback_rate=fb_rate,
            classical_sec_mean=float(np.mean(class_mcops)),
            sqrt_mean=float(np.mean(sqrt_mcops)),
            random_mean=float(np.mean(rand_mcops)),
            basis_selection_counts=basis_counts,
        )
        results.append(sr)

        print(f"  {lam:>5.2f}  {sr.algo_mcop_mean:>7.4f}  {sr.opt_mcop:>7.4f}  "
              f"{sr.competitive_ratio_mean:>7.4f}  {fb_rate*100:>10.1f}%  "
              f"{sr.classical_sec_mean:>8.4f}  {sr.sqrt_mean:>7.4f}  "
              f"{sr.random_mean:>7.4f}")

    print(f"{'='*65}\n")
    return results


# ─────────────────────────────────────────────────────────────
# 7. ANALYTICAL RESULTS
# ─────────────────────────────────────────────────────────────

def print_alpha_table():
    """Print the alpha(M) table for all bases."""
    print("\n  Basis Parameters (Proposition 1)")
    print(f"  {'Basis':>6}  {'α(M)':>8}  {'Slope':>8}  {'MCOP(λ=1)':>10}")
    print(f"  {'-'*38}")
    for name in sorted(ALPHA, key=lambda n: -ALPHA[n]):
        a = ALPHA[name]
        slope = (2*a - 1) / 4
        mcop1 = a / 2
        print(f"  {name:>6}  {a:>8.6f}  {slope:>8.6f}  {mcop1:>10.6f}")
    print()


def print_formula_verification(lam_values):
    """Verify and report closed-form vs numerical MCOP."""
    print("\n  Formula Verification (closed-form vs numerical)")
    all_ok = verify_formula(lam_values)
    if all_ok:
        print("  ✓ All values match within tolerance 1e-10\n")
    else:
        print("  ✗ Mismatches found — see above\n")


# ─────────────────────────────────────────────────────────────
# 8. PLOTTING
# ─────────────────────────────────────────────────────────────

STYLE = {
    "fig_bg":    "#0d1117",
    "ax_bg":     "#161b22",
    "grid":      "#21262d",
    "text":      "#e6edf3",
    "subtext":   "#8b949e",
    "algo":      "#58a6ff",
    "optimal":   "#3fb950",
    "class_sec": "#d29922",
    "sqrt":      "#bc8cff",
    "random":    "#f85149",
    "fallback":  "#ff7b72",
    "spvt_bound":"#ffa657",
}


def apply_dark_style(fig, axes_list):
    fig.patch.set_facecolor(STYLE["fig_bg"])
    for ax in axes_list:
        ax.set_facecolor(STYLE["ax_bg"])
        ax.tick_params(colors=STYLE["subtext"], labelsize=9)
        ax.xaxis.label.set_color(STYLE["text"])
        ax.yaxis.label.set_color(STYLE["text"])
        ax.title.set_color(STYLE["text"])
        for spine in ax.spines.values():
            spine.set_edgecolor(STYLE["grid"])
        ax.grid(color=STYLE["grid"], linewidth=0.6, alpha=0.8)


def plot_results(results: List[SimulationResult], save_path: str = None):
    lams  = [r.lam for r in results]
    algo  = [r.algo_mcop_mean for r in results]
    algo_std = [r.algo_mcop_std for r in results]
    opt   = [r.opt_mcop for r in results]
    ratio = [r.competitive_ratio_mean for r in results]
    ratio_std = [r.competitive_ratio_std for r in results]
    fallb = [r.fallback_rate * 100 for r in results]
    csec  = [r.classical_sec_mean for r in results]
    sqrts = [r.sqrt_mean for r in results]
    rands = [r.random_mean for r in results]

    fig = plt.figure(figsize=(16, 10), facecolor=STYLE["fig_bg"])
    fig.suptitle(
        "Quantum Measurement Selection via SPVT Double-Threshold Algorithm",
        color=STYLE["text"], fontsize=14, fontweight="bold", y=0.98
    )

    gs = gridspec.GridSpec(2, 3, figure=fig,
                           hspace=0.42, wspace=0.35,
                           left=0.07, right=0.97, top=0.92, bottom=0.08)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[1, 0])
    ax5 = fig.add_subplot(gs[1, 1])
    ax6 = fig.add_subplot(gs[1, 2])

    apply_dark_style(fig, [ax1, ax2, ax3, ax4, ax5, ax6])

    # ── Plot 1: MCOP vs lambda ──────────────────────────────
    ax1.plot(lams, opt, "o--", color=STYLE["optimal"],
             label="Optimal", lw=1.8, ms=6)
    ax1.errorbar(lams, algo, yerr=algo_std, fmt="s-",
                 color=STYLE["algo"], label="Algorithm",
                 lw=2, ms=6, capsize=3, elinewidth=1)
    # Theoretical line from Corollary
    lam_theory = np.linspace(0, 1, 200)
    ax1.plot(lam_theory, 0.25 + 0.25*lam_theory, "--",
             color=STYLE["text"], alpha=0.3, lw=1, label="Theory: 0.25+0.25λ")
    ax1.set_xlabel("Entanglement Strength λ")
    ax1.set_ylabel("MCOP")
    ax1.set_title("① MCOP vs Entanglement Strength")
    ax1.legend(fontsize=8, facecolor=STYLE["ax_bg"],
               labelcolor=STYLE["text"], edgecolor=STYLE["grid"])

    # ── Plot 2: Competitive Ratio ───────────────────────────
    ax2.axhline(y=1.83683, color=STYLE["spvt_bound"], lw=1.5,
                linestyle="--", label="SPVT upper bound (1.837)")
    ax2.axhline(y=1.76239, color=STYLE["spvt_bound"], lw=1,
                linestyle=":", alpha=0.7, label="SPVT lower bound (1.762)")
    ax2.axhline(y=1.0, color=STYLE["grid"], lw=1, linestyle="-", alpha=0.5)
    ax2.errorbar(lams, ratio, yerr=ratio_std, fmt="o-",
                 color=STYLE["algo"], lw=2, ms=6, capsize=3,
                 label="Empirical ratio")
    ax2.set_xlabel("Entanglement Strength λ")
    ax2.set_ylabel("Competitive Ratio (Opt / Algo)")
    ax2.set_title("② Empirical vs Theoretical Bounds")
    ax2.legend(fontsize=8, facecolor=STYLE["ax_bg"],
               labelcolor=STYLE["text"], edgecolor=STYLE["grid"])

    # ── Plot 3: Fallback Rate ───────────────────────────────
    bars = ax3.bar(lams, fallb, width=0.06, color=STYLE["fallback"],
                   alpha=0.85, edgecolor=STYLE["grid"], linewidth=0.5)
    for bar, v in zip(bars, fallb):
        ax3.text(bar.get_x() + bar.get_width()/2, v + 0.3,
                 f"{v:.1f}%", ha="center", va="bottom",
                 color=STYLE["text"], fontsize=7.5)
    ax3.set_xlabel("Entanglement Strength λ")
    ax3.set_ylabel("Fallback Rate (%)")
    ax3.set_title("③ Fallback Rate by λ")
    ax3.set_ylim(0, max(fallb) * 1.35)

    # ── Plot 4: Baseline Comparison ─────────────────────────
    ax4.plot(lams, opt,   "o--", color=STYLE["optimal"],   label="Optimal",     lw=1.8, ms=5)
    ax4.plot(lams, algo,  "s-",  color=STYLE["algo"],      label="Algorithm",   lw=2,   ms=6)
    ax4.plot(lams, csec,  "^-",  color=STYLE["class_sec"], label="Classical Sec.", lw=1.5, ms=5)
    ax4.plot(lams, sqrts, "v-",  color=STYLE["sqrt"],      label="√n Strategy", lw=1.5, ms=5)
    ax4.plot(lams, rands, "D-",  color=STYLE["random"],    label="Random",      lw=1.5, ms=5)
    ax4.set_xlabel("Entanglement Strength λ")
    ax4.set_ylabel("Mean MCOP")
    ax4.set_title("④ Algorithm vs Baseline Strategies")
    ax4.legend(fontsize=8, facecolor=STYLE["ax_bg"],
               labelcolor=STYLE["text"], edgecolor=STYLE["grid"])

    # ── Plot 5: Alpha(M) for each basis (bar chart) ─────────
    basis_labels = list(ALPHA.keys())
    alpha_vals = [ALPHA[n] for n in basis_labels]
    colors_bar = [STYLE["algo"] if a > 0.6 else STYLE["subtext"] for a in alpha_vals]
    bars5 = ax5.bar(basis_labels, alpha_vals, color=colors_bar,
                    edgecolor=STYLE["grid"], linewidth=0.5)
    ax5.axhline(y=0.5, color=STYLE["random"], lw=1.2,
                linestyle="--", alpha=0.7, label="α=0.5 (uniform)")
    for bar, v in zip(bars5, alpha_vals):
        ax5.text(bar.get_x() + bar.get_width()/2, v + 0.01,
                 f"{v:.3f}", ha="center", va="bottom",
                 color=STYLE["text"], fontsize=8)
    ax5.set_xlabel("Measurement Basis")
    ax5.set_ylabel("α(M)")
    ax5.set_title("⑤ α(M) per Basis (Proposition 1)")
    ax5.set_ylim(0, 1.15)
    ax5.legend(fontsize=8, facecolor=STYLE["ax_bg"],
               labelcolor=STYLE["text"], edgecolor=STYLE["grid"])

    # ── Plot 6: Basis Selection Frequency (last lambda) ─────
    last = results[-1]
    names = list(last.basis_selection_counts.keys())
    counts = [last.basis_selection_counts[n] for n in names]
    total = sum(counts)
    fracs = [c / total * 100 for c in counts]
    bar_colors = [STYLE["algo"] if n == "Z" else STYLE["subtext"] for n in names]
    bars6 = ax6.bar(names, fracs, color=bar_colors,
                    edgecolor=STYLE["grid"], linewidth=0.5)
    for bar, v in zip(bars6, fracs):
        if v > 0:
            ax6.text(bar.get_x() + bar.get_width()/2, v + 0.5,
                     f"{v:.1f}%", ha="center", va="bottom",
                     color=STYLE["text"], fontsize=8)
    ax6.set_xlabel("Selected Basis")
    ax6.set_ylabel("Selection Frequency (%)")
    ax6.set_title(f"⑥ Basis Selection Frequency (λ={last.lam})")

    plt.savefig(save_path or "quantum_spvt_results.png",
                dpi=160, bbox_inches="tight",
                facecolor=STYLE["fig_bg"])
    print(f"  Plot saved → {save_path or 'quantum_spvt_results.png'}")
    plt.close()


# ─────────────────────────────────────────────────────────────
# 9. MAIN
# ─────────────────────────────────────────────────────────────

def main():
    print("\n" + "="*65)
    print("  QUANTUM MEASUREMENT SELECTION VIA SPVT")
    print("  Full Simulation with Bell States & 7 Measurement Bases")
    print("="*65)

    # ── Verification ────────────────────────────────────────
    lam_values = [0.10, 0.30, 0.50, 0.70, 0.80, 0.90, 0.95, 0.99]

    print_alpha_table()
    print_formula_verification(lam_values)

    # Sanity check on density matrices
    print("  Density Matrix Validation:")
    for lam in [0.0, 0.5, 1.0]:
        rho = bell_state_rho(lam)
        ok = is_valid_density_matrix(rho)
        print(f"    lambda={lam:.1f}  →  valid={ok}  "
              f"(trace={np.trace(rho).real:.6f})")
    print()

    # ── Simulation ──────────────────────────────────────────
    results = run_simulation(
        lam_values=lam_values,
        n_trials=1000,
        t1=0.296151,
        t2=0.805018,
        seed=42,
    )

    # ── Summary statistics ──────────────────────────────────
    print("  Summary")
    print(f"  {'─'*50}")
    avg_ratio    = np.mean([r.competitive_ratio_mean for r in results])
    avg_fallback = np.mean([r.fallback_rate for r in results]) * 100
    print(f"  Average competitive ratio : {avg_ratio:.4f}")
    print(f"  Average fallback rate     : {avg_fallback:.1f}%")
    print(f"  SPVT weak lower bound     : 1.76239")
    print(f"  SPVT weak upper bound     : 1.83683")
    print(f"  Empirical below bound?    : "
          f"{'YES — restricted quantum structure' if avg_ratio < 1.76239 else 'NO'}")

    # ── Plots ───────────────────────────────────────────────
    print()
    plot_results(results, save_path="quantum_spvt_results.png")

    print("\n  Done.\n")


if __name__ == "__main__":
    main()
