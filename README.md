# FIFA World Cup 2026 — Bayesian Forecasting & Monte Carlo Simulation

**Author:** Diego Lozano León · Mathematics, UNAM

An independent sports analytics project that estimates international football team strengths and converts them into probabilistic match and tournament forecasts. The framework combines hierarchical Bayesian inference, Poisson goal models, Dixon–Coles score corrections and nested Monte Carlo simulation for the 48-team FIFA World Cup 2026 format.

## Key features

- Confederation-level partial pooling for team attack and defensive parameters.
- Time-weighted historical international results, with a two-year half-life and reduced weight for friendlies.
- Posterior inference using PyMC and the No-U-Turn Sampler (NUTS).
- Match-level score distributions and win/draw/loss probabilities.
- Tournament simulation across 12 groups, eight qualifying third-place teams and knockout rounds.
- Separate propagation of parameter uncertainty and match-level randomness.
- HTML forecast reports and JSON simulation outputs.

## Statistical methodology

### Hierarchical Poisson model

For a match between teams $i$ and $j$, the baseline goal counts are modeled as

$$
Y_i \sim \operatorname{Poisson}(\lambda_i), \qquad
Y_j \sim \operatorname{Poisson}(\lambda_j).
$$

The training model uses log-linear scoring intensities:

$$
\log \lambda_i = \beta_0 + a_i + d_j + hI_{\mathrm{nonneutral}},
\qquad
\log \lambda_j = \beta_0 + a_j + d_i.
$$

Here $a_i$ represents attacking strength, $d_i$ defensive vulnerability, $h$ the home advantage and $\beta_0$ the baseline scoring rate. In tournament forecasts, the home-advantage term is applied to host nations.

Team-level parameters are partially pooled by confederation, for example:

$$
a_i = \mu_{a,c(i)} + \sigma_a z_i, \qquad z_i \sim \mathcal N(0,1).
$$

The model is fitted to a six-year rolling window of historical matches using a weighted log-likelihood. Match weights decay exponentially with age:

$$
w(t)=2^{-t/2},
$$

where $t$ is measured in years. Friendlies receive an additional multiplier of 0.5. Posterior samples are retained jointly rather than reducing all parameters to point estimates.

### Dixon–Coles correction

The match prediction and integrated tournament engines adjust the baseline Poisson score matrix for dependence in low-scoring outcomes (0–0, 0–1, 1–0 and 1–1). The corrected matrix is normalized before deriving outcome probabilities. Some forecast scripts use a fixed correction parameter of $\rho=-0.05$.

### Nested Monte Carlo simulation

The tournament simulator draws model parameters from the joint posterior in an outer loop and simulates multiple tournaments for each draw in an inner loop. This distinguishes epistemic uncertainty about team strengths from aleatory uncertainty in match results.

With the default settings, 200 posterior draws and 150 tournament simulations per draw produce 30,000 simulated tournaments. Outputs include advancement probabilities and a 90% posterior interval for championship probabilities estimated across parameter draws. Finite inner-loop simulation also contributes Monte Carlo error to these intervals.

## Repository structure

| File | Purpose |
|---|---|
| `core.py` | Poisson model utilities, Dixon–Coles correction and probability calculations |
| `1_actualizar_data.py` | Download updated international match results |
| `2_reentrenar.py` | Fit the hierarchical Bayesian model and save posterior samples |
| `hier_posterior.npz` | Saved posterior parameter draws |
| `predecir_jornada.py` | Generate match forecast cards and score distributions |
| `simulador_fifa26.py` | Group standings, third-place allocation and knockout bracket logic |
| `montecarlo_torneo.py` | Nested tournament simulation and probability summaries |
| `montecarloj1.py` | Experimental conditional simulation and ensemble extension |
| `integrated_sim.py` | Earlier integrated Bayesian tournament simulation |
| `build_hier.py`, `wc_sim_bayes.py` | Earlier model and simulation implementations |
| `match_cards.py`, `score_cards.py`, `outright_blend.py` | Match and market probability analysis experiments |
| `mundial.html` | Archived HTML report presenting an earlier 4,000-tournament simulation |

## Getting started

Python 3.11 is a suitable starting environment. From the repository root:

```bash
git clone https://github.com/lozdie/Mundial-2026-Poisson.git
cd Mundial-2026-Poisson
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scipy statsmodels pymc arviz
```

To generate match predictions using the included posterior snapshot, edit the `PARTIDOS` list in `predecir_jornada.py`, then run:

```bash
python predecir_jornada.py
```

This writes `jornada.html` and `jornada_matrices.json`. PNG rendering is optional and requires `wkhtmltoimage`.

To simulate the tournament using that snapshot:

```bash
python montecarlo_torneo.py 200 150
```

The script writes `montecarlo_resultados.json`. For a larger simulation, use `400 300` (120,000 simulated tournaments). Open `mundial.html` in a browser to inspect the archived example report.

### Retraining

```bash
python 1_actualizar_data.py
python 2_reentrenar.py 500 700
```

The second command runs four MCMC chains and replaces `hier_posterior.npz`. Preserve the original snapshot if you want to compare forecasts. The retraining script uses the current date; reproducing a historical pre-tournament forecast requires setting an appropriate historical cutoff and excluding future results.

## Data source

Historical international football results: [martj42/international_results](https://github.com/martj42/international_results). The download script retrieves `results.csv` from that project. The dataset itself is not bundled in this snapshot.

## Limitations and reproducibility

- This is a research and portfolio project; no out-of-sample calibration or accuracy claims are made here.
- Goal intensities are estimated from historical scores, not shot-level expected-goals data. Team strength can change with squad selection, injuries and tactical adjustments.
- Tournament rules and tie-breaking are computational implementations; exact equivalence to every official rule has not been independently validated.
- The conditional ensemble script requires `ensemble_core.py` and `ensemble_config.json`, which are not included in this snapshot. `score_cards.py` also requires the missing `all_group_odds.csv`. These are experimental modules, not part of the basic workflow above.
- Dependencies are not version-pinned in this snapshot. The saved posterior and archived report represent historical model states; retraining on newer data will not reproduce them exactly.
- Some auxiliary scripts explore market odds and probability blending. They are research experiments, not betting recommendations.

## Author

**Diego Lozano León** — Mathematics undergraduate at the National Autonomous University of Mexico (UNAM), with interests in statistical inference, stochastic processes and sports analytics.

[LinkedIn](https://www.linkedin.com/in/diego-lozano-leon/) · [GitHub](https://github.com/lozdie)
