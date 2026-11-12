import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from scipy.special import expit
from scipy.special import xlogy
from scipy.stats import pearsonr
from harness import Dataset

from models import incremental_r2

d = Dataset("data/shared_effects", replicate=0)

stats = d.sumstats("EUR")

R = d.ld("EUR")
beta_marginal = stats["beta"]
N = stats["n"]

print("LD matrix shape:", R.shape)
print("Marginal effects shape:", beta_marginal.shape)
print("Discovery sample size:", N)

block_of_snp = stats["block_of_snp"]

def e_step(R, beta_marginal, N, u, t, gamma,
           t_eps, t_beta, pi, block_of_snp):

    len_marginal = len(beta_marginal)

    for j in range(len_marginal):

        t[j] = N * R[j, j] * t_eps + t_beta

        ld_sum = 0
        for i in range(len_marginal):
            # include variants in the same LD block
            if i != j and block_of_snp[i] == block_of_snp[j]:
                ld_sum += gamma[i] * u[i] * R[i, j]

        u[j] = N * t_eps / t[j] * (beta_marginal[j] - ld_sum)

        u_j = (
            np.log(pi / (1 - pi))
            + 0.5 * np.log(t_beta / t[j])
            + 0.5 * t[j] * u[j]**2
        )

        gamma[j] = expit(u_j)

    gamma = np.clip(gamma, 0.01, 0.99)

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

    pi = sum_gamma / len_gamma

    return t_beta, pi

def calc_elbo(R, beta_marginal, N, u, t, gamma, t_eps, t_beta, pi, block_of_snp):

  M = len(beta_marginal)

  # FIRST TERM
  t1 = N / 2 * np.log(t_eps) - t_eps / 2 * N

  for j in range(M):
    t1 += t_eps * gamma[j] * u[j] * (N * beta_marginal[j])
    t1 -= t_eps/2 * gamma[j] * (u[j]**2 + 1 / t[j]) * (N * R[j,j])


  for j in range(M):
    for k in range(j + 1, M):
      if block_of_snp[j] == block_of_snp[k]:
        t1 -= t_eps * gamma[j] * u[j] * gamma[k] * u[k] * (N * R[k,j])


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
    gamma = np.full(M, 0.01)

    t_eps = 1
    t_beta = 200
    pi = 0.01

    elbos = []
    tolerance = 1e-7
    converged = False

    for i in range(num_iterations):

        old_effects = gamma * u

        u, t, gamma = e_step(
            R, beta_marginal, N, u, t, gamma,
            t_eps, t_beta, pi, block_of_snp
        )

        t_beta, pi = m_step(u, t, gamma)

        elbo = calc_elbo(
            R, beta_marginal, N, u, t, gamma,
            t_eps, t_beta, pi, block_of_snp
        )

        elbos.append(elbo)

        new_effects = gamma * u
        change = np.max(np.abs(new_effects - old_effects))

        print(i + 1, "ELBO:", elbo, "Max weight change:", change)

        if change < tolerance:
            converged = True
            print("Converged after", i + 1, "iterations")
            break

    if not converged:
        print("reached iteration limit before convergence")

    out_dir = Path("outputs/stage1")
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.scatter(range(1, len(elbos) + 1), elbos)
    plt.xlabel("Iteration")
    plt.ylabel("ELBO")
    plt.title(f"{source} source fitting")
    plt.tight_layout()
    plt.savefig(out_dir / f"{source}_elbo.png", dpi=200)
    plt.close()

    return u, t, gamma, t_beta, pi, elbos


sources = ["EUR", "AFR", "EAS", "SAS", "AMR"]

all_results = {}
source_weights = {}

for source in sources:

    print("\nFitting source:", source)

    stats = d.sumstats(source)
    R = d.ld(source)
    beta_marginal = stats["beta"]
    N = stats["n"]
    block_of_snp = stats["block_of_snp"]

    u, t, gamma, t_beta, pi, elbos = run(
        R, beta_marginal, N, 500, block_of_snp,
        source=source
    )

    effects = gamma * u
    source_weights[source] = effects.copy()

    # evaluate fixed weights on every cohort
    results = {}

    for population in d.eval_populations:

        ev = d.eval_cohort(population)

        X_eval = ev["dosage"]
        y_eval = ev["y"]

        X_mean = X_eval.mean(axis=0)
        X_sd = X_eval.std(axis=0)
        X_sd[X_sd < 1e-8] = 1

        X_eval = (X_eval - X_mean) / X_sd

        eval_pred = X_eval @ effects

        results[population] = incremental_r2(
            y_eval,
            eval_pred,
            ev["covariates"]
        )

    all_results[source] = results

transfer_matrix = pd.DataFrame.from_dict(
    all_results, orient="index"
)

print("\nTransfer incremental R^2:")
print(transfer_matrix.round(4))

transfer_matrix.to_csv("outputs/stage1/transfer_matrix.csv")
