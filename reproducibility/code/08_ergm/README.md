# Valued ERGM · Models 1–4

The response is the joint-publication count on the connected backbone (1,632 authors, 2,189 ties, 8,478 counts). The coefficients describe contemporaneous conditional associations. [Inputs](../../data/08_ergm/selected/README.md) · [Results](../../results/08_ergm/selected/README.md) · [Dependencies](../../../environment/R_PACKAGES.md)

| Paper column | Added terms (previous terms retained) | Number of coefficients | AIC | BIC |
|---|---|---:|---:|---:|
| Model 1 | impactgap, topicsim, catbreadth | 13 | 34658.3 | 34815.6 |
| Model 2 | pubcount | 14 | 34304.1 | 34473.5 |
| Model 3 | strhole | 15 | 34078.3 | 34259.8 |
| Model 4 | tiespan, leadshare | 17 | 34010.5 | 34216.3 |

Run `Rscript --vanilla 01_valued_ergm_models.R OPTION` here. Use `--check` for archived estimates, `--rebuild` for covariates, `--tables` for CSVs, `--figures` for JPGs and `--all` to refit. Refits integrate directly to Model 1. Published likelihoods used an additional intermediate point.

## Statistics

With m ties, n authors and degree dᵢ, the two fixed log-mass terms are −2 × choose(m,2)/n and −0.04 × Σᵢ choose(dᵢ,2). All four models estimate nonzero and sum. Let f(k,a) = exp(a) × [1 − (1 − exp(−a))ᵏ].

| Paper term | Statistic |
|---|---|
| nonzero, sum | Number of positive ties and total Full count. |
| gwdegree | f(dᵢ, 0.5) on the binary support. |
| closed, repeat_esp | For each positive tie with s shared neighbors, I(s > 0) and f(s, 0.7) − I(s > 0), respectively. |
| transweight_sat | For tie ij, T = min(yᵢⱼ, maxₖ min(yᵢₖ,yₖⱼ)), with contribution 1 − exp(−max(T−1,0)/5). |
| atleast(2) | I(y ≥ 2). |
| count_mid, high10 | min(max(y−2,0),8) and min(max(y−10,0),10). |
| tail_sq100 | max(y−20,0)² / 100, with a strictly negative coefficient for summability. |
| impactgap, pubcount, strhole, topicsim, catbreadth | Corresponding dyadic value multiplied by I(y > 0). |
| tiespan, leadshare | Corresponding dyadic value multiplied by y. |

## Inference

Each fit starts chains at the observed graph and a unit-weight path. The two seed batches are 20260801–05 and 20260811–15. The first seed supplies the reported estimates. Standard errors include Monte Carlo uncertainty. Stars use unadjusted two-sided Wald tests.

The first fit per batch supplies 1,000 simulations. Check sufficient statistics at 95% and ten designated summaries at 99%. Connectivity is fixed by the support.
