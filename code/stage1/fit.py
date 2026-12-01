"""Stage 1 VIPRS fitting and transfer evaluation for one simulation replicate."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from tqdm import tqdm

from harness import Dataset, SCENARIOS
from models import incremental_r2
from prsdata import POPS

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "stage1"

def e_step(R, beta_marginal, N, u, t, gamma,
           t_eps, t_beta, pi, neighbors):

    len_marginal = len(beta_marginal)

    for j in range(len_marginal):

        t[j] = N * R[j, j] * t_eps + t_beta

        ix = neighbors[j]
        ld_sum = (gamma[ix] * u[ix]) @ R[ix, j]

        u[j] = N * t_eps / t[j] * (beta_marginal[j] - ld_sum)

        u_j = (
            np.log(pi / (1 - pi))
            + 0.5 * np.log(t_beta / t[j])
            + 0.5 * t[j] * u[j]**2
        )

        gamma[j] = expit(np.clip(u_j, -25, 25))  # Bound log-odds before the sigmoid.

    return u, t, gamma

def m_step(u, t, gamma):
    len_gamma = len(gamma)

    sum_top = 0
    sum_gamma = 0

    for j in range(len_gamma):
        sum_top += gamma[j] * (u[j]**2 + 1 / t[j])
        sum_gamma += gamma[j]

    t_beta_invt = sum_top / sum_gamma
    t_beta = 1 / t_beta_invt

    pi = np.clip(sum_gamma / len_gamma, 1e-12, 1 - 1e-12)  # Keep log-odds finite.

    return t_beta, pi

def calc_elbo(R, beta_marginal, N, u, t, gamma, t_eps, t_beta, pi, later_neighbors):

  M = len(beta_marginal)

  # FIRST TERM
  t1 = N / 2 * np.log(t_eps) - t_eps / 2 * N

  for j in range(M):
    t1 += t_eps * gamma[j] * u[j] * (N * beta_marginal[j])
    t1 -= t_eps/2 * gamma[j] * (u[j]**2 + 1 / t[j]) * (N * R[j,j])


  weights = gamma * u
  for j in range(M):
    ix = later_neighbors[j]  # k > j counts each pair once.
    t1 -= t_eps * N * weights[j] * (weights[ix] @ R[ix, j])


  # SECOND TERM
  t2 = 0

  for j in range(M):
    t2 += -0.5 * np.log(2 * np.pi / t_beta)
    t2 -= t_beta / 2 * gamma[j] * (u[j]**2 + 1 / t[j])

  # THIRD TERM
  t3 = 0

  for j in range(M):
    t3 += gamma[j] * np.log(pi) + (1 - gamma[j]) * np.log(1 - pi)

  # FORTH TERM
  t4 = 0

  for j in range(M):
    t4 += -0.5 * np.log(2 * np.pi / t_beta)
    t4-= 0.5 * gamma[j] * np.log(t_beta)

  # FIFTH TERM
  t5 = 0

  for j in range(M):
    t5 += gamma[j] * np.log(gamma[j]) + (1 - gamma[j]) * np.log(1 - gamma[j])


  # TOTAL
  elbo = t1 + t2 + t3 - t4 - t5

  return elbo


def run(R, beta_marginal, N, num_iterations, block_of_snp, source="EUR"):

    M = len(beta_marginal)

    u = np.zeros(M)
    t = np.ones(M)
    h2 = 0.6               # Heritability from the data release.
    pi = 0.01              # M * pi = expected number of included SNPs initially.
    gamma = np.full(M, pi)
    t_eps = 1 / (1 - h2)   # sigma_eps^2 = 1 - h2; precision is its reciprocal.
    t_beta = M * pi / h2   # VIPRS paper: sigma_beta^2 = h2 / (M * pi).

    groups = [np.flatnonzero(block_of_snp == b) for b in np.unique(block_of_snp)]
    neighbors = {j: group[group != j] for group in groups for j in group}
    later_neighbors = {j: group[group > j] for group in groups for j in group}

    elbos = []
    tolerance = 1e-7
    with tqdm(total=num_iterations, desc=f"Fitting {source}", unit="sweep",
              dynamic_ncols=True) as progress:
        for _ in range(num_iterations):
            old_effects = gamma * u
            u, t, gamma = e_step(
                R, beta_marginal, N, u, t, gamma,
                t_eps, t_beta, pi, neighbors
            )
            t_beta, pi = m_step(u, t, gamma)
            elbo = calc_elbo(
                R, beta_marginal, N, u, t, gamma,
                t_eps, t_beta, pi, later_neighbors
            )
            elbos.append(elbo)
            change = np.max(np.abs(gamma * u - old_effects))
            progress.set_postfix_str(
                f"ELBO={elbo:.4f}, max_weight_change={change:.3e}", refresh=False
            )
            progress.update(1)
            if change < tolerance:
                break

    return u, t, gamma, t_beta, pi, elbos


def target_scores(dataset, weights):
    """Fit genotype and PRS scaling on target training individuals."""
    def standardize(values):
        train = values[dataset.idx_train]
        mean = train.mean(axis=0)
        sd = train.std(axis=0)
        sd[sd < 1e-8] = 1.0
        return (values - mean) / sd, mean, sd

    dosage, genotype_mean, genotype_sd = standardize(dataset.dosage.astype(float))
    scores, score_mean, score_sd = standardize(dosage @ weights.T)
    scaling = dict(genotype_mean=genotype_mean, genotype_sd=genotype_sd,
                   score_mean=score_mean, score_sd=score_sd)
    return scores, scaling


def run_replicate(scenario, replicate):
    scenario_dir = ROOT / "data" / scenario
    dataset = Dataset(str(scenario_dir), replicate)
    print(f"Stage 1 | {scenario} | replicate {replicate}", flush=True)
    weights = []
    for source in POPS:
        stats = dataset.sumstats(source)
        u, _, gamma, _, _, _ = run(dataset.ld(source), stats["beta"], stats["n"],
                                    500, stats["block_of_snp"], source=source)
        weights.append(gamma * u)
    weights = np.stack(weights)

    transfer = pd.DataFrame(index=POPS, columns=dataset.eval_populations, dtype=float)
    for population in dataset.eval_populations:
        cohort = dataset.eval_cohort(population)
        dosage = cohort["dosage"]
        sd = dosage.std(axis=0)
        sd[sd < 1e-8] = 1.0
        predictions = ((dosage - dosage.mean(axis=0)) / sd) @ weights.T
        for col, source in enumerate(POPS):
            transfer.loc[source, population] = incremental_r2(
                cohort["y"], predictions[:, col], cohort["covariates"]
            )

    scores, scaling = target_scores(dataset, weights)
    frame = pd.DataFrame(scores, columns=[f"{source}_viprs" for source in POPS])
    with np.load(scenario_dir / "genotypes.npz") as genotypes:
        frame.insert(0, "iid", genotypes["iid"])

    out = RESULTS / scenario / f"rep_{replicate:02d}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "source_weights.npz", populations=POPS, weights=weights, **scaling)
    frame.to_csv(out / "target_scores.csv", index=False)
    transfer.to_csv(out / "transfer_matrix.csv")
    return transfer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog="For batch options: python stage1_run.py --all --help")
    parser.add_argument("--scenario", choices=SCENARIOS, default="shared_effects")
    parser.add_argument("--replicate", type=int, default=0)
    args = parser.parse_args(argv)
    run_replicate(args.scenario, args.replicate)


if __name__ == "__main__":
    main()
