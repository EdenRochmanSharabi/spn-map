"""State shared by the recursive calls of `branch_and_bound`."""
mutable struct Search
    const spn::SPN
    const isquery::BitVector
    const det::Vector{Bool}
    const vals::Vector{Float64}
    best::MAPResult
    nodes::Int
end

"""
Exact MAP by depth-first branch and bound in the style of Huang, Chavira and
Darwiche (2006). Branches on query variables under sum nodes not certified
deterministic; prunes with the hybrid bound of `upper_bound`; once no such variable
is free the bound is exact and the rest is decoded in one pass. The incumbent starts
at the max-product solution. Exponential in the worst case.
"""
function branch_and_bound(spn::SPN, query, evidence::Assignment=unassigned(spn))
    isquery, hidden = roles(spn, query, evidence)
    det = determinism_flags(spn, hidden)
    s = Search(spn, isquery, det, zeros(length(spn)), max_product(spn, query, evidence), 0)
    expand!(s, copy(evidence))
    return MAPResult(s.best.x, s.best.logvalue, s.nodes)
end

function expand!(s::Search, x::Assignment)
    s.nodes += 1
    hasfree = free_flags(s.spn, s.isquery, x)
    bound = upward!(s.vals, s.spn, x, s.isquery, BitVector(hasfree .& s.det))[end]
    bound <= s.best.logvalue && return
    v = branch_variable(s, hasfree, x)
    if v === nothing
        y = decode!(copy(x), s.spn, s.vals, hasfree)
        lv = logmarginal(s.spn, y)
        lv > s.best.logvalue && (s.best = MAPResult(y, lv, 0))
        return
    end
    for state in 1:s.spn.card[v]
        x[v] = state
        expand!(s, x)
    end
    x[v] = missing
    return
end

"""
Smallest free query variable under an undetermined sum node that still has a free
query variable, or `nothing` when the bound is exact.
"""
function branch_variable(s::Search, hasfree::BitVector, x::Assignment)
    v = nothing
    for (i, n) in enumerate(s.spn.nodes)
        (n isa SumNode && hasfree[i] && !s.det[i]) || continue
        for u in s.spn.scopes[i]
            s.isquery[u] && ismissing(x[u]) && (v === nothing || u < v) && (v = u)
        end
    end
    return v
end

"""
Exact MAP in time O(|S| + |N| * d^w * |S|) (Proposition 2 of the note): sum nodes
certified deterministic are maximised, and each top-most undetermined sum node with
a free query variable (an "island") is solved by enumerating its own free query
variables. `w` is `nondeterministic_width`; `nodes` counts enumerated assignments.
"""
function island_map(spn::SPN, query, evidence::Assignment=unassigned(spn))
    isquery, hidden = roles(spn, query, evidence)
    det = determinism_flags(spn, hidden)
    hasfree = free_flags(spn, isquery, evidence)
    island = BitVector([n isa SumNode && hasfree[i] && !det[i] for (i, n) in enumerate(spn.nodes)])
    needed = needed_nodes(spn, island)
    vals, scratch = zeros(length(spn)), zeros(length(spn))
    best = Dict{Int,Assignment}()
    work = 0
    for (i, n) in enumerate(spn.nodes)
        needed[i] || continue
        if island[i]
            vals[i], best[i], k = solve_island(spn, i, isquery, evidence, scratch)
            work += k
        else
            vals[i] = node_value(n, i, vals, evidence, isquery, hasfree)
        end
    end
    x = decode!(copy(evidence), spn, vals, hasfree, best)
    return MAPResult(x, logmarginal(spn, x), work)
end

"""Nodes reachable from the root without passing through an island."""
function needed_nodes(spn::SPN, island::BitVector)
    needed = falses(length(spn))
    needed[root(spn)] = true
    for i in length(spn):-1:1
        n = spn.nodes[i]
        (needed[i] && !island[i] && !(n isa Leaf)) || continue
        needed[n.children] .= true
    end
    return needed
end

"""Best value and assignment of node `i` by enumerating its free query variables."""
function solve_island(spn::SPN, i::Int, isquery::BitVector, evidence::Assignment, scratch)
    vars = [v for v in spn.scopes[i] if isquery[v] && ismissing(evidence[v])]
    nomax = (falses(nvars(spn)), falses(length(spn)))
    x, bestx, bestv, k = copy(evidence), copy(evidence), -Inf, 0
    for states in Iterators.product((1:spn.card[v] for v in vars)...)
        x[vars] .= states
        k += 1
        lv = upward!(scratch, spn, x, nomax...; upto=i)[i]
        lv > bestv && (bestv = lv; bestx = copy(x))
    end
    return bestv, bestx, k
end
