"""Random point of the probability simplex (flat Dirichlet)."""
function random_simplex(rng::AbstractRNG, k::Int)
    w = -log.(rand(rng, k))
    return w ./ sum(w)
end

"""
Random smooth, decomposable, tree-shaped SPN over `n` variables with `card` states.
Sum and product layers alternate; a product splits its scope into at most `nprod`
random blocks. A sum node whose scope meets `split_vars` is deterministic: it splits
on one of those variables, with one child per state. Every other sum node is a
non-deterministic mixture of `nsum` children. After `depth` sum layers, products
are fully factorised.
"""
function random_spn(rng::AbstractRNG, n::Int; card::Int=2, nsum::Int=3, nprod::Int=2,
                    depth::Int=3, split_vars::BitSet=BitSet())
    spn = SPN(fill(card, n))
    g = (; rng, nsum, nprod, split_vars)
    build_sum!(spn, g, collect(1:n), depth)
    return spn
end

random_leaf!(spn, g, v) = leaf!(spn, v, random_simplex(g.rng, spn.card[v]))

function build_sum!(spn, g, scope, depth)
    splits = intersect(scope, g.split_vars)
    isempty(splits) || return build_split!(spn, g, scope, rand(g.rng, splits), depth)
    kids = [build_prod!(spn, g, scope, depth) for _ in 1:g.nsum]
    return sumnode!(spn, kids, random_simplex(g.rng, g.nsum))
end

function build_split!(spn, g, scope, s, depth)
    rest = setdiff(scope, s)
    kids = map(1:spn.card[s]) do state
        point = leaf!(spn, s, [k == state ? 1.0 : 0.0 for k in 1:spn.card[s]])
        isempty(rest) ? point : prodnode!(spn, [point, build_prod!(spn, g, rest, depth)])
    end
    return sumnode!(spn, kids, random_simplex(g.rng, spn.card[s]))
end

function build_prod!(spn, g, scope, depth)
    length(scope) == 1 && return random_leaf!(spn, g, only(scope))
    kids = map(product_blocks(g, scope, depth)) do block
        length(block) == 1 ? random_leaf!(spn, g, only(block)) : build_sum!(spn, g, block, depth - 1)
    end
    return prodnode!(spn, kids)
end

"""
Random blocks of a product's scope. When the scope mixes split and non-split
variables, the non-split ones stay together, so non-deterministic sum nodes form
"islands" over them below the deterministic part.
"""
function product_blocks(g, scope, depth)
    nblocks = depth <= 1 ? length(scope) : min(g.nprod, length(scope))
    island = setdiff(scope, g.split_vars)
    (isempty(island) || length(island) == length(scope)) && return random_partition(g.rng, scope, nblocks)
    rest = setdiff(scope, island)
    return [[island]; random_partition(g.rng, rest, clamp(nblocks - 1, 1, length(rest)))]
end

"""Split `scope` into `k` non-empty blocks uniformly at random."""
function random_partition(rng::AbstractRNG, scope::Vector{Int}, k::Int)
    perm = shuffle(rng, scope)
    cuts = sort(randperm(rng, length(scope) - 1)[1:k-1])
    bounds = [0; cuts; length(scope)]
    return [perm[bounds[j]+1:bounds[j+1]] for j in 1:k]
end

"""
SPN of height two encoding maximum independent set on the graph with adjacency
lists `nbrs` (Conaty, Mauá and de Campos 2017, Thm. 1): max_x S(x) = alpha(G)/c
with c = sum_i 2^(n - deg(i) - 1). State 2 of a variable means "in the set".
"""
function mis_spn(nbrs::Vector{Vector{Int}})
    n = length(nbrs)
    spn = SPN(fill(2, n))
    kids = map(1:n) do i
        leaves = map(1:n) do j
            p_in = j == i ? 1.0 : j in nbrs[i] ? 0.0 : 0.5
            leaf!(spn, j, [1 - p_in, p_in])
        end
        prodnode!(spn, leaves)
    end
    w = [2.0^(n - length(nbrs[i]) - 1) for i in 1:n]
    sumnode!(spn, kids, w ./ sum(w))
    return spn
end
