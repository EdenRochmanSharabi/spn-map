# SPNMap: when is MAP tractable in non-selective sum-product networks?

PlantingSpace lists this as an example research question
(<https://planting.space/examples/>, "Probabilistics"):
*"Under what conditions can we tractably find MAP in non-selective Sum-Product Networks?"*
This repository answers it with a short note (`note/spn_map.pdf`), a Julia package and
reproducible experiments.

## The answer in five lines

1. In general it is hopeless: MAP is NP-hard already for tree SPNs of height 2 and not
   approximable within 2^(s^ε) for height 3 (Conaty, Mauá, de Campos, UAI 2017).
2. Max-product is exact when every sum node containing a query variable is deterministic
   *with respect to the query* (selectivity for MPE; marginal/Q-determinism for marginal MAP).
3. Selectivity alone is not enough for marginal MAP (naive Bayes with a hidden class is
   selective, and marginal MAP in it is NP-hard).
4. Beyond that, exact MAP costs O(|N| · d^w · |S|), where w is the largest number of query
   variables under a non-deterministic sum node: fixed-parameter tractable in w, and
   non-determinism over marginalised (latent) variables is free.
5. The width cannot be replaced by the number of non-deterministic nodes, height, tree shape
   or fan-in; in the general case use argmax-product and branch and bound with circuit bounds.

## Run

Requires Julia >= 1.10 (no third-party packages).

```sh
julia --project -e 'using Pkg; Pkg.test()'      # tests: every solver against brute force
julia --project experiments/run.jl              # experiments -> results/
cd note && latexmk -pdf spn_map.tex             # the note (reads tables from results/)
```

## Package

```julia
using SPNMap, Random
spn = random_spn(MersenneTwister(1), 12; split_vars=BitSet(1:9))  # islands over X10..X12
nondeterministic_width(spn, 1:12, Assignment(missing, 12))         # 3
island_map(spn, 1:12)          # exact, exponential only in the width
branch_and_bound(spn, 1:12)    # exact, general
max_product(spn, 1:12); argmax_product(spn, 1:12)                  # approximate
```

Solvers take a query set and an evidence `Assignment` (`missing` = not observed); variables
in neither are summed out (marginal MAP).

## Results

Median over 20 random instances per row; gap = log S(x*) − log S(x̂); "exact" = fraction
with gap ≤ 1e-9. Full tables: `results/*_summary.csv` and the note.

Random non-selective SPNs, MPE, n = 18 (optimum by brute force):

<!-- render:random -->
| method | exact | mean gap | max gap | median ms | median nodes |
|---|---|---|---|---|---|
| brute force | 1.00 | 0.00e+00 | 0.00e+00 | 2.31e+03 | 0 |
| max-product | 0.55 | 7.91e-02 | 3.96e-01 | 0.0168 | 1 |
| argmax-product | 0.90 | 1.06e-02 | 1.38e-01 | 0.598 | 1 |
| branch and bound | 1.00 | 0.00e+00 | 0.00e+00 | 2.04 | 267 |
<!-- /render:random -->

SPNs whose non-deterministic sum nodes cover w query variables (n = 30), median ms:

<!-- render:islands -->
| w | island (exact) | branch and bound | max-product | argmax-product |
|---|---|---|---|---|
| 0 | 0.0775 | 0.0767 | 0.00596 | 0.121 |
| 2 | 0.103 | 0.0929 | 0.0055 | 0.075 |
| 4 | 0.16 | 0.128 | 0.00694 | 0.158 |
| 6 | 0.387 | 0.172 | 0.00754 | 0.201 |
| 8 | 1.19 | 0.211 | 0.0079 | 0.217 |
| 10 | 4.68 | 0.294 | 0.00829 | 0.243 |
| 12 | 29.7 | 0.31 | 0.0109 | 0.265 |
<!-- /render:islands -->

Maximum-independent-set SPNs (Conaty et al. reduction), n = 20:

<!-- render:mis -->
| method | exact | mean gap | max gap | median ms | median nodes |
|---|---|---|---|---|---|
| branch and bound | 1.00 | 0.00e+00 | 0.00e+00 | 2.8 | 778 |
| max-product | 0.00 | 2.02e+00 | 2.20e+00 | 0.00627 | 1 |
| argmax-product | 0.00 | 2.02e+00 | 2.20e+00 | 0.0545 | 1 |
<!-- /render:mis -->

Argmax-product is not always at least as good as max-product, contrary to the first part of
Thm. 5 of Conaty et al. (arXiv v5); the note gives a two-variable counterexample (also a
regression test).
