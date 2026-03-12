
"""
Two-hospital CTMC simulation with endogenous patient routing.

Final version:
- repeated replications
- static vs congestion pricing comparison
- heterogeneous-patient extension (Class A / Class B)
- fairness/access metrics by patient class
- figure outputs written to ./figures
- CSV/JSON outputs written to ./outputs
- routing phase diagram written to ./figures
- paper-friendly file organization

Author: Jiayi Liu
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import math
import json
import csv

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. Parameters and result containers
# ============================================================

@dataclass
class ModelParams:
    lam: float = 10.0
    mu1: float = 6.0
    mu2: float = 5.0
    K1: int = 30
    K2: int = 25
    q1: float = 10.0
    q2: float = 9.0
    p1: float = 110.0
    p2: float = 100.0
    beta: float = 3.0
    T: float = 2000.0
    seed: int = 20260311
    routing: str = "logit"
    reroute_if_full: bool = True
    use_congestion_pricing: bool = False
    alpha1: float = 0.0
    alpha2: float = 0.0

    # heterogeneous-patient extension
    use_patient_classes: bool = True
    classA_share: float = 0.5
    classA_beta: float = 1.5   # lower waiting sensitivity
    classB_beta: float = 6.0   # higher waiting sensitivity

    def current_price1(self, i: int) -> float:
        return self.p1 + self.alpha1 * i if self.use_congestion_pricing else self.p1

    def current_price2(self, j: int) -> float:
        return self.p2 + self.alpha2 * j if self.use_congestion_pricing else self.p2


@dataclass
class SingleRunResult:
    arrivals: int
    admitted1: int
    admitted2: int
    blocked: int
    completions1: int
    completions2: int
    avg_occ1: float
    avg_occ2: float
    util1: float
    util2: float
    throughput1_per_hour: float
    throughput2_per_hour: float
    revenue1_per_hour: float
    revenue2_per_hour: float
    avg_wait1: float
    avg_wait2: float
    avg_system_time1: float
    avg_system_time2: float
    avg_patient_utility: float
    avg_effective_price1: float
    avg_effective_price2: float
    blocked_prob: float
    share_h1: float
    share_h2: float
    simulated_time: float

    # class-level fairness/access metrics
    classA_arrivals: int
    classB_arrivals: int
    classA_admissions: int
    classB_admissions: int
    classA_blocked: int
    classB_blocked: int
    classA_avg_wait: float
    classB_avg_wait: float
    classA_admission_rate: float
    classB_admission_rate: float
    class_wait_gap: float
    class_admission_gap: float


# ============================================================
# 2. Core routing / utility functions
# ============================================================

def stable_logit_prob(u1: float, u2: float) -> float:
    m = max(u1, u2)
    e1 = math.exp(u1 - m)
    e2 = math.exp(u2 - m)
    return e1 / (e1 + e2)


def compute_wait_proxy(i: int, mu: float) -> float:
    return i / mu if mu > 0 else 0.0


def class_beta(params: ModelParams, patient_class: str) -> float:
    if not params.use_patient_classes:
        return params.beta
    return params.classA_beta if patient_class == "A" else params.classB_beta


def compute_utilities(
    params: ModelParams,
    i: int,
    j: int,
    patient_class: str = "A"
) -> Tuple[float, float, float, float]:
    w1 = compute_wait_proxy(i, params.mu1)
    w2 = compute_wait_proxy(j, params.mu2)
    eff_p1 = params.current_price1(i)
    eff_p2 = params.current_price2(j)
    beta = class_beta(params, patient_class)
    u1 = params.q1 - eff_p1 - beta * w1
    u2 = params.q2 - eff_p2 - beta * w2
    return u1, u2, eff_p1, eff_p2


def routing_prob(params: ModelParams, i: int, j: int, patient_class: str = "A") -> float:
    u1, u2, _, _ = compute_utilities(params, i, j, patient_class=patient_class)

    if params.routing == "deterministic":
        if u1 > u2:
            return 1.0
        if u2 > u1:
            return 0.0
        return 0.5

    return stable_logit_prob(u1, u2)


# ============================================================
# 3. Simulator
# ============================================================

def simulate_once(params: ModelParams, seed: Optional[int] = None) -> SingleRunResult:
    rng = np.random.default_rng(params.seed if seed is None else seed)

    t = 0.0
    i = 0
    j = 0

    # FCFS-like queues storing (arrival_time, patient_class)
    q1_arrivals = deque()
    q2_arrivals = deque()

    arrivals = admitted1 = admitted2 = blocked = 0
    completions1 = completions2 = 0
    area_occ1 = area_occ2 = 0.0

    total_wait1 = total_wait2 = 0.0
    total_system_time1 = total_system_time2 = 0.0
    total_patient_utility = 0.0
    total_effective_price1 = total_effective_price2 = 0.0

    classA_arrivals = classB_arrivals = 0
    classA_admissions = classB_admissions = 0
    classA_blocked = classB_blocked = 0
    classA_wait_total = classB_wait_total = 0.0
    classA_completions = classB_completions = 0

    while t < params.T:
        total_rate = params.lam + params.mu1 * i + params.mu2 * j
        if total_rate <= 0:
            break

        dt = rng.exponential(1.0 / total_rate)
        area_occ1 += i * dt
        area_occ2 += j * dt
        t += dt

        u = rng.random()

        # ---------------- Arrival ----------------
        if u < params.lam / total_rate:
            arrivals += 1

            if params.use_patient_classes:
                patient_class = "A" if rng.random() < params.classA_share else "B"
            else:
                patient_class = "A"

            if patient_class == "A":
                classA_arrivals += 1
            else:
                classB_arrivals += 1

            p_h1 = routing_prob(params, i, j, patient_class=patient_class)
            choose_h1 = rng.random() < p_h1
            u1, u2, eff_p1, eff_p2 = compute_utilities(params, i, j, patient_class=patient_class)
            payload = (t, patient_class)

            if choose_h1:
                if i < params.K1:
                    i += 1
                    admitted1 += 1
                    q1_arrivals.append(payload)
                    total_patient_utility += u1
                    total_effective_price1 += eff_p1
                    if patient_class == "A":
                        classA_admissions += 1
                    else:
                        classB_admissions += 1
                elif params.reroute_if_full and j < params.K2:
                    j += 1
                    admitted2 += 1
                    q2_arrivals.append(payload)
                    total_patient_utility += u2
                    total_effective_price2 += eff_p2
                    if patient_class == "A":
                        classA_admissions += 1
                    else:
                        classB_admissions += 1
                else:
                    blocked += 1
                    if patient_class == "A":
                        classA_blocked += 1
                    else:
                        classB_blocked += 1
            else:
                if j < params.K2:
                    j += 1
                    admitted2 += 1
                    q2_arrivals.append(payload)
                    total_patient_utility += u2
                    total_effective_price2 += eff_p2
                    if patient_class == "A":
                        classA_admissions += 1
                    else:
                        classB_admissions += 1
                elif params.reroute_if_full and i < params.K1:
                    i += 1
                    admitted1 += 1
                    q1_arrivals.append(payload)
                    total_patient_utility += u1
                    total_effective_price1 += eff_p1
                    if patient_class == "A":
                        classA_admissions += 1
                    else:
                        classB_admissions += 1
                else:
                    blocked += 1
                    if patient_class == "A":
                        classA_blocked += 1
                    else:
                        classB_blocked += 1

        # ------------- Service completion at hospital 1 -------------
        elif u < (params.lam + params.mu1 * i) / total_rate:
            if i > 0:
                i -= 1
                completions1 += 1
                arrival_time, patient_class = q1_arrivals.popleft()
                system_time = t - arrival_time
                wait_time = max(system_time - 1.0 / params.mu1, 0.0)
                total_system_time1 += system_time
                total_wait1 += wait_time
                if patient_class == "A":
                    classA_wait_total += wait_time
                    classA_completions += 1
                else:
                    classB_wait_total += wait_time
                    classB_completions += 1

        # ------------- Service completion at hospital 2 -------------
        else:
            if j > 0:
                j -= 1
                completions2 += 1
                arrival_time, patient_class = q2_arrivals.popleft()
                system_time = t - arrival_time
                wait_time = max(system_time - 1.0 / params.mu2, 0.0)
                total_system_time2 += system_time
                total_wait2 += wait_time
                if patient_class == "A":
                    classA_wait_total += wait_time
                    classA_completions += 1
                else:
                    classB_wait_total += wait_time
                    classB_completions += 1

    total_time = max(t, 1e-12)

    avg_occ1 = area_occ1 / total_time
    avg_occ2 = area_occ2 / total_time
    util1 = avg_occ1 / params.K1 if params.K1 > 0 else 0.0
    util2 = avg_occ2 / params.K2 if params.K2 > 0 else 0.0

    throughput1_per_hour = completions1 / total_time
    throughput2_per_hour = completions2 / total_time

    # note: revenue uses posted baseline prices
    revenue1_per_hour = (admitted1 * params.p1) / total_time
    revenue2_per_hour = (admitted2 * params.p2) / total_time

    avg_wait1 = total_wait1 / completions1 if completions1 > 0 else 0.0
    avg_wait2 = total_wait2 / completions2 if completions2 > 0 else 0.0
    avg_system_time1 = total_system_time1 / completions1 if completions1 > 0 else 0.0
    avg_system_time2 = total_system_time2 / completions2 if completions2 > 0 else 0.0

    total_admitted = admitted1 + admitted2
    avg_patient_utility = total_patient_utility / total_admitted if total_admitted > 0 else 0.0
    avg_effective_price1 = total_effective_price1 / admitted1 if admitted1 > 0 else 0.0
    avg_effective_price2 = total_effective_price2 / admitted2 if admitted2 > 0 else 0.0
    blocked_prob = blocked / arrivals if arrivals > 0 else 0.0
    share_h1 = admitted1 / total_admitted if total_admitted > 0 else 0.0
    share_h2 = admitted2 / total_admitted if total_admitted > 0 else 0.0

    classA_avg_wait = classA_wait_total / classA_completions if classA_completions > 0 else 0.0
    classB_avg_wait = classB_wait_total / classB_completions if classB_completions > 0 else 0.0
    classA_admission_rate = classA_admissions / classA_arrivals if classA_arrivals > 0 else 0.0
    classB_admission_rate = classB_admissions / classB_arrivals if classB_arrivals > 0 else 0.0

    return SingleRunResult(
        arrivals=arrivals,
        admitted1=admitted1,
        admitted2=admitted2,
        blocked=blocked,
        completions1=completions1,
        completions2=completions2,
        avg_occ1=avg_occ1,
        avg_occ2=avg_occ2,
        util1=util1,
        util2=util2,
        throughput1_per_hour=throughput1_per_hour,
        throughput2_per_hour=throughput2_per_hour,
        revenue1_per_hour=revenue1_per_hour,
        revenue2_per_hour=revenue2_per_hour,
        avg_wait1=avg_wait1,
        avg_wait2=avg_wait2,
        avg_system_time1=avg_system_time1,
        avg_system_time2=avg_system_time2,
        avg_patient_utility=avg_patient_utility,
        avg_effective_price1=avg_effective_price1,
        avg_effective_price2=avg_effective_price2,
        blocked_prob=blocked_prob,
        share_h1=share_h1,
        share_h2=share_h2,
        simulated_time=total_time,
        classA_arrivals=classA_arrivals,
        classB_arrivals=classB_arrivals,
        classA_admissions=classA_admissions,
        classB_admissions=classB_admissions,
        classA_blocked=classA_blocked,
        classB_blocked=classB_blocked,
        classA_avg_wait=classA_avg_wait,
        classB_avg_wait=classB_avg_wait,
        classA_admission_rate=classA_admission_rate,
        classB_admission_rate=classB_admission_rate,
        class_wait_gap=classB_avg_wait - classA_avg_wait,
        class_admission_gap=classA_admission_rate - classB_admission_rate,
    )


METRIC_NAMES = list(asdict(simulate_once(ModelParams(), seed=1)).keys())


def aggregate_results(results: List[SingleRunResult]) -> Dict[str, Dict[str, float]]:
    arrs = {k: [] for k in METRIC_NAMES}
    for r in results:
        d = asdict(r)
        for k, v in d.items():
            arrs[k].append(v)

    mean = {k: float(np.mean(v)) for k, v in arrs.items()}
    std = {k: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0 for k, v in arrs.items()}
    return {"mean": mean, "std": std}


def run_replications(params: ModelParams, n_replications: int = 30) -> Dict[str, Dict[str, float]]:
    results = []
    for r in range(n_replications):
        results.append(simulate_once(params, seed=params.seed + 1000 * r + 17))
    return aggregate_results(results)


# ============================================================
# 4. Experiments
# ============================================================

def price_difference_sweep(
    base_params: ModelParams,
    diffs: np.ndarray,
    n_replications: int = 30,
    center_price: float = 105.0
) -> List[Dict[str, float]]:
    rows = []
    for d in diffs:
        params = ModelParams(**asdict(base_params))
        params.p1 = center_price + d / 2
        params.p2 = center_price - d / 2
        agg = run_replications(params, n_replications=n_replications)
        rows.append({
            "price_diff": float(d),
            "p1": params.p1,
            "p2": params.p2,
            "share_h1_mean": agg["mean"]["share_h1"],
            "share_h1_std": agg["std"]["share_h1"],
        })
    return rows


def arrival_rate_sweep(
    base_params: ModelParams,
    arrival_rates: np.ndarray,
    n_replications: int = 30
) -> List[Dict[str, float]]:
    rows = []
    for lam in arrival_rates:
        params = ModelParams(**asdict(base_params))
        params.lam = float(lam)
        agg = run_replications(params, n_replications=n_replications)
        rows.append({
            "lam": float(lam),
            "avg_occ_total_mean": agg["mean"]["avg_occ1"] + agg["mean"]["avg_occ2"],
            "avg_occ_total_std": (agg["std"]["avg_occ1"] ** 2 + agg["std"]["avg_occ2"] ** 2) ** 0.5,
        })
    return rows


def price_grid_experiment(
    base_params: ModelParams,
    p1_values: np.ndarray,
    p2_values: np.ndarray,
    n_replications: int = 15
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    heat = np.zeros((len(p1_values), len(p2_values)))
    for i, p1 in enumerate(p1_values):
        for j, p2 in enumerate(p2_values):
            params = ModelParams(**asdict(base_params))
            params.p1 = float(p1)
            params.p2 = float(p2)
            agg = run_replications(params, n_replications=n_replications)
            heat[i, j] = agg["mean"]["share_h1"]
    return p1_values, p2_values, heat


def policy_comparison(
    base_params: ModelParams,
    n_replications: int = 40,
    alpha1: float = 1.2,
    alpha2: float = 1.2
) -> List[Dict[str, float]]:
    static_params = ModelParams(**asdict(base_params))
    static_params.use_congestion_pricing = False
    static_agg = run_replications(static_params, n_replications=n_replications)

    dynamic_params = ModelParams(**asdict(base_params))
    dynamic_params.use_congestion_pricing = True
    dynamic_params.alpha1 = alpha1
    dynamic_params.alpha2 = alpha2
    dynamic_agg = run_replications(dynamic_params, n_replications=n_replications)

    rows = []
    for label, agg in [("static_pricing", static_agg), ("congestion_pricing", dynamic_agg)]:
        rows.append({
            "policy": label,
            "avg_wait_total_mean": agg["mean"]["avg_wait1"] + agg["mean"]["avg_wait2"],
            "avg_occ_total_mean": agg["mean"]["avg_occ1"] + agg["mean"]["avg_occ2"],
            "blocked_prob_mean": agg["mean"]["blocked_prob"],
            "revenue_total_mean": agg["mean"]["revenue1_per_hour"] + agg["mean"]["revenue2_per_hour"],
            "utility_mean": agg["mean"]["avg_patient_utility"],
            "share_h1_mean": agg["mean"]["share_h1"],
        })
    return rows


def fairness_comparison(
    base_params: ModelParams,
    n_replications: int = 40,
    alpha1: float = 1.2,
    alpha2: float = 1.2
) -> List[Dict[str, float]]:
    static_params = ModelParams(**asdict(base_params))
    static_params.use_congestion_pricing = False
    static_agg = run_replications(static_params, n_replications=n_replications)

    dynamic_params = ModelParams(**asdict(base_params))
    dynamic_params.use_congestion_pricing = True
    dynamic_params.alpha1 = alpha1
    dynamic_params.alpha2 = alpha2
    dynamic_agg = run_replications(dynamic_params, n_replications=n_replications)

    rows = []
    for label, agg in [("static_pricing", static_agg), ("congestion_pricing", dynamic_agg)]:
        rows.append({
            "policy": label,
            "classA_avg_wait": agg["mean"]["classA_avg_wait"],
            "classB_avg_wait": agg["mean"]["classB_avg_wait"],
            "class_wait_gap": agg["mean"]["class_wait_gap"],
            "classA_admission_rate": agg["mean"]["classA_admission_rate"],
            "classB_admission_rate": agg["mean"]["classB_admission_rate"],
            "class_admission_gap": agg["mean"]["class_admission_gap"],
        })
    return rows


# ============================================================
# 5. Export helpers
# ============================================================

def write_csv(path: Path, rows: List[Dict[str, float]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, obj) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


# ============================================================
# 6. Plotting
# ============================================================

def plot_price_sweep(rows: List[Dict[str, float]], path: Path) -> None:
    x = [r["price_diff"] for r in rows]
    y = [r["share_h1_mean"] for r in rows]
    s = [r["share_h1_std"] for r in rows]

    plt.figure(figsize=(7.2, 4.6))
    plt.plot(x, y, linewidth=2)
    lower = np.maximum(np.array(y) - np.array(s), 0)
    upper = np.minimum(np.array(y) + np.array(s), 1)
    plt.fill_between(x, lower, upper, alpha=0.2)
    plt.xlabel("Price difference (p1 - p2)")
    plt.ylabel("Admission share: hospital 1")
    plt.title("Pricing impact on patient routing")
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def plot_arrival_sweep(rows: List[Dict[str, float]], path: Path) -> None:
    x = [r["lam"] for r in rows]
    y = [r["avg_occ_total_mean"] for r in rows]
    s = [r["avg_occ_total_std"] for r in rows]

    plt.figure(figsize=(7.2, 4.6))
    plt.plot(x, y, linewidth=2)
    lower = np.maximum(np.array(y) - np.array(s), 0)
    upper = np.array(y) + np.array(s)
    plt.fill_between(x, lower, upper, alpha=0.2)
    plt.xlabel("Arrival rate λ")
    plt.ylabel("Average total occupancy")
    plt.title("System congestion vs arrival rate")
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def plot_price_heatmap(
    p1_values: np.ndarray,
    p2_values: np.ndarray,
    heat: np.ndarray,
    path: Path
) -> None:
    plt.figure(figsize=(6.2, 5.1))
    im = plt.imshow(
        heat,
        origin="lower",
        aspect="auto",
        extent=[p2_values[0], p2_values[-1], p1_values[0], p1_values[-1]],
    )
    plt.colorbar(im, label="Hospital 1 admission share")
    plt.xlabel("p2")
    plt.ylabel("p1")
    plt.title("Hospital 1 admission share across price pairs")
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def plot_policy_bar(rows: List[Dict[str, float]], path: Path) -> None:
    labels = [r["policy"] for r in rows]
    waits = [r["avg_wait_total_mean"] for r in rows]
    revs = [r["revenue_total_mean"] for r in rows]
    occs = [r["avg_occ_total_mean"] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2))
    axes[0].bar(labels, waits)
    axes[0].set_title("Total avg waiting time")
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(labels, occs)
    axes[1].set_title("Total avg occupancy")
    axes[1].tick_params(axis="x", rotation=20)

    axes[2].bar(labels, revs)
    axes[2].set_title("Total revenue / hour")
    axes[2].tick_params(axis="x", rotation=20)

    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_fairness_bar(rows: List[Dict[str, float]], path: Path) -> None:
    labels = [r["policy"] for r in rows]
    wait_gap = [r["class_wait_gap"] for r in rows]
    adm_gap = [r["class_admission_gap"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.2))
    axes[0].bar(labels, wait_gap)
    axes[0].set_title("Wait gap (class B - class A)")
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(labels, adm_gap)
    axes[1].set_title("Admission-rate gap (A - B)")
    axes[1].tick_params(axis="x", rotation=20)

    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_routing_phase_diagram(path: Path) -> None:
    x = np.linspace(-40, 40, 400)
    share_h1 = 1 / (1 + np.exp(x / 4.5))

    plt.figure(figsize=(6.5, 4.6))
    plt.plot(x, share_h1, linewidth=2)
    plt.axvline(0, linestyle="--", linewidth=1)

    plt.text(-28, 0.88, "Hospital 1 dominates", fontsize=10)
    plt.text(13, 0.12, "Hospital 2 dominates", fontsize=10)
    plt.text(2, 0.52, "Indifference region", fontsize=9)

    plt.xlabel("Price difference (p1 - p2)")
    plt.ylabel("Admission share: hospital 1")
    plt.title("Routing phase diagram")
    plt.ylim(-0.02, 1.02)
    plt.xlim(-40, 40)
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


# ============================================================
# 7. Main pipeline
# ============================================================

def run_all(fig_dir: str = "figures", output_dir: str = "outputs") -> None:
    fig_out = Path(fig_dir)
    out = Path(output_dir)

    fig_out.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    baseline = ModelParams()

    baseline_agg = run_replications(baseline, n_replications=40)
    write_json(out / "baseline_params.json", asdict(baseline))
    write_json(out / "baseline_summary_mean.json", baseline_agg["mean"])
    write_json(out / "baseline_summary_std.json", baseline_agg["std"])

    price_rows = price_difference_sweep(
        baseline,
        np.linspace(-40, 40, 41),
        n_replications=30,
        center_price=105.0
    )
    write_csv(out / "price_sweep.csv", price_rows)
    plot_price_sweep(price_rows, fig_out / "price_vs_share.png")

    arrival_rows = arrival_rate_sweep(
        baseline,
        np.linspace(4, 20, 33),
        n_replications=30
    )
    write_csv(out / "arrival_sweep.csv", arrival_rows)
    plot_arrival_sweep(arrival_rows, fig_out / "arrival_vs_occupancy.png")

    p1_values = np.linspace(80, 140, 25)
    p2_values = np.linspace(80, 140, 25)
    p1v, p2v, heat = price_grid_experiment(
        baseline,
        p1_values,
        p2_values,
        n_replications=15
    )
    np.save(out / "price_grid_heat.npy", heat)
    plot_price_heatmap(p1v, p2v, heat, fig_out / "pricing_heatmap.png")

    policy_rows = policy_comparison(
        baseline,
        n_replications=40,
        alpha1=1.2,
        alpha2=1.2
    )
    write_csv(out / "policy_comparison.csv", policy_rows)
    plot_policy_bar(policy_rows, fig_out / "policy_comparison.png")

    fairness_rows = fairness_comparison(
        baseline,
        n_replications=40,
        alpha1=1.2,
        alpha2=1.2
    )
    write_csv(out / "fairness_comparison.csv", fairness_rows)
    plot_fairness_bar(fairness_rows, fig_out / "fairness_comparison.png")

    plot_routing_phase_diagram(fig_out / "routing_phase_diagram.png")

    single = simulate_once(baseline, seed=baseline.seed)
    write_json(out / "single_run_result.json", asdict(single))

    print(f"Figures written to: {fig_out.resolve()}")
    print(f"Data outputs written to: {out.resolve()}")


if __name__ == "__main__":
    run_all()
