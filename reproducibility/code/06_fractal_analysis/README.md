# Renormalization-group analysis

At each scale b, assign unclaimed nodes within ⌊(b−1)/2⌋ hops of each uncovered center in descending degree order. Collapse boxes, discard loops and merge parallel edges. For the [archived Active graph](../../../visualizations/fractal_analysis/data/rg_flow_data.npz) (17,119 nodes, 58,099 edges), fit the normalized approximation to [Rozenfeld et al. (2010)](https://doi.org/10.1103/PhysRevLett.104.025701).

$$z_b = z_* + (z_{in}-z_*)x_b^{\lambda},\qquad x_b=N_0/N_b,\qquad z_b=2m_b/N_b.$$

Count each coordinate once. The input fixes the amplitude. Seven trees fall below the connected reference floor 2 − 2/N₀. The other eight contractions (b = 3, 5, …, 17) give λ̂ = −0.4696 and R² = 0.8281 by nonlinear least squares on mean degree. The reference estimate reaches the floor. The phase interpretation applies to the fitted scales.

[The estimator](03_fractal_rg_flow.py) and [plotter](../../../visualizations/fractal_analysis/code/fractal_rg_flow.py) use the same fitting function. To contract a graph from author records, pass `--records CSV` to the estimator. Equal-degree nodes follow input order.
