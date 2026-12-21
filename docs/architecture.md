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

* **`retail-demand-tft` Blend:** Averages external temporal forecast means with the uncensored mean prior to computing the service quantile.
* **`Deep-RL-Replenish` De-Biasing:** Replaces capped stockout sales with `latent_demand = inventory + excess_demand` so reinforcement learning agents never learn to under-order after repeated stockouts.
* **Case-Pack Alignment:** Rounds the resulting `order_up_to` quantity upward to the configured `case_pack` multiple.
