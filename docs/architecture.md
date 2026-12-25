# Demand-Uncensor Architecture

## 1. Censored Negative Binomial Likelihood

Daily quick-commerce SKU demand $D_t$ is modeled as an overdispersed Negative Binomial distribution parameterized by daily mean $\mu > 0$ and dispersion $r > 0$, with variance $\mu + \mu^2 / r$ and success probability $p = r / (r + \mu)$.

When a dark store starts the day with inventory $I_t$ and records sales $s_t = \min(D_t, I_t)$:

* **In-stock day ($s_t < I_t$, `stockout = False`):** Demand was observed exactly, contributing $\log P(D = s_t \mid \mu, r)$.
* **Sellout day ($s_t = I_t \ge 1$, `stockout = True`):** Demand met or exceeded available stock, contributing the survival log-probability:
  $$\log P(D \ge I_t \mid \mu, r) = \log I_{1 - p}(I_t, r)$$
* **Zero opening stock ($I_t = 0$, `stockout = True`):** $P(D \ge 0) = 1$, contributing $0$ to the log-likelihood.

Optimization runs unconstrained in $(\log \mu, \log r)$ via Nelder-Mead simplex search (`src/optimize.py`). A central finite-difference Hessian yields the asymptotic covariance and nominal $90\%$ Wald confidence interval on $\mu$.

---

## 2. Excess Demand & Multi-Day Service Quantiles

On sellout days ($D \ge I_t$), the expected unrecorded lost demand follows the exact Negative Binomial shift identity:

$$E[D \mid D \ge I_t] = \mu \cdot \frac{P_{\text{NB}(r+1, p)}(D' \ge I_t - 1)}{P_{\text{NB}(r, p)}(D \ge I_t)}, \qquad \text{excess} = E[D \mid D \ge I_t] - I_t$$

Because the sum of $L$ independent identically distributed $\text{NB}(r, p)$ days is $\text{NB}(L \cdot r, p)$, the $q$-service-level order-up-to target across a two-day replenishment cycle (`lead_time = 2`, `service = 0.95`) is evaluated analytically via `service_quantile(mu, r, lead_time=2, service=0.95)`.

---

## 3. Retail AI Mesh (`ReplenishmentBridge`)

```
retail-demand-tft (tft_mean) ──┐
                               ├──▶ ReplenishmentBridge.order_up_to() ──▶ Case-Pack PO Target
Demand-Uncensor (mu_hat, r) ───┴──▶ ReplenishmentBridge.impute_latent_history() ──▶ Deep-RL-Replenish
```

* **`retail-demand-tft` Blend:** `blend_mean(censored_mean, tft_mean)` averages external temporal forecast means with `censored_mean` (weighted by `tft_weight`, defaulting to `0.50`) prior to computing the service quantile.
* **`Deep-RL-Replenish` De-Biasing:** `impute_latent_history()` replaces capped stockout sales with `latent_demand = inventory + excess_demand` so reinforcement learning agents never learn to under-order after repeated stockouts.
* **Case-Pack Alignment:** `order_up_to()` rounds the resulting two-day service quantile upward to the configured `case_pack` multiple.
* **Fair Holdout Evaluation:** `fill_from_fits()` evaluates `Censored NB`, `Sales mean`, and `Drop stockouts` using the same Negative Binomial service quantile and shared dispersion `r_hat`, isolating mean-recovery gains while listing `Sales mean (Poisson)` separately.

---

## 4. Continuous Sales Adaptation (`src/gamma.py` & FreshRetailNet-50K)

Normalized retail datasets such as **FreshRetailNet-50K** (`sale_amount`) report scaled continuous quantities rather than raw integer unit counts. `src/gamma.py` replaces the discrete Negative Binomial likelihood with a **Right-Censored Hurdle Gamma** likelihood:

* **In-stock positive day ($s_t > 0$, `stockout = False`):** $\log f(s_t \mid k, \theta)$ with $\theta = \mu_+ / k$.
* **In-stock zero day ($s_t = 0$, `stockout = False`):** Empirical point-mass weight $1 - \pi_+$, where total expected demand is $\mu = \pi_+ \mu_+$.
* **Censored day ($s_t \ge \text{cap}_t > 0$, `stockout = True`):** Upper tail survival $\log \text{gammaincc}(k, \text{cap}_t / \theta)$.
* **Excess demand above cap:** Exact ratio identity $E[D_+ \mid D_+ \ge c] = \mu_+ \, \text{gammaincc}(k + 1, c / \theta) / \text{gammaincc}(k, c / \theta)$.
