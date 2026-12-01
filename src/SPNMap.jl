"""
Exact and approximate MAP inference in (non-selective) sum-product networks over
categorical variables. See `note/spn_map.pdf` for the definitions and proofs.
"""
module SPNMap

using Random

export SPN, Leaf, SumNode, ProdNode, Assignment, MAPResult,
    add!, leaf!, sumnode!, prodnode!, nvars, logvalue, logmarginal,
    is_smooth, is_decomposable, split_variable, is_qdeterministic_bruteforce,
    nondeterministic_width,
    max_product, argmax_product, brute_force_map, branch_and_bound, island_map, upper_bound,
    random_spn, mis_spn

include("circuit.jl")
include("structure.jl")
include("inference.jl")
include("search.jl")
include("generators.jl")

end
