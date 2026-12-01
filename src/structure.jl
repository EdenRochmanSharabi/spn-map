"""Smooth (complete): every sum node's children have the same scope."""
is_smooth(spn::SPN) = all(enumerate(spn.nodes)) do (i, n)
    !(n isa SumNode) || all(c -> spn.scopes[c] == spn.scopes[i], n.children)
end

"""Decomposable: every product node's children have pairwise disjoint scopes."""
is_decomposable(spn::SPN) = all(enumerate(spn.nodes)) do (i, n)
    !(n isa ProdNode) || sum(c -> length(spn.scopes[c]), n.children) == length(spn.scopes[i])
end

"""
States of variable `v` (in the scope of node `i`) that node `i` can give positive
mass to: an over-approximation of the projection of its support onto `v`.
"""
function value_support(spn::SPN, i::Int, v::Int, memo::Dict{Tuple{Int,Int},BitSet})
    haskey(memo, (i, v)) && return memo[(i, v)]
    n = spn.nodes[i]
    s = if n isa Leaf
        BitSet(findall(>(-Inf), n.logp))
    elseif n isa ProdNode
        value_support(spn, only(c for c in n.children if v in spn.scopes[c]), v, memo)
    else
        live = [c for (c, lw) in zip(n.children, n.logw) if lw > -Inf]
        mapreduce(c -> value_support(spn, c, v, memo), union, live; init=BitSet())
    end
    memo[(i, v)] = s
    return s
end

"""
A variable in `candidates` on which the children of sum node `i` have pairwise
disjoint value supports, or `nothing`. Such a variable certifies that at most one
child is non-zero once it is fixed (a sufficient test for determinism).
"""
function split_variable(spn::SPN, i::Int, candidates::BitSet,
                        memo=Dict{Tuple{Int,Int},BitSet}())
    n = spn.nodes[i]
    n isa SumNode || return nothing
    for v in intersect(spn.scopes[i], candidates)
        seen = BitSet()
        disjoint = true
        for c in n.children
            s = value_support(spn, c, v, memo)
            disjoint = isempty(intersect(seen, s))
            disjoint || break
            union!(seen, s)
        end
        disjoint && return v
    end
    return nothing
end

"""
Per-node flag: true for leaves and products, and for sum nodes that have a split
variable among the non-hidden variables (so they are deterministic with respect to
query plus evidence variables).
"""
function determinism_flags(spn::SPN, hidden::BitVector)
    visible = BitSet(findall(!, hidden))
    memo = Dict{Tuple{Int,Int},BitSet}()
    return [!(n isa SumNode) || split_variable(spn, i, visible, memo) !== nothing
            for (i, n) in enumerate(spn.nodes)]
end

"""
Non-deterministic query width w: the largest number of query variables in the
scope of a sum node not certified deterministic (0 if there is none).
`island_map` is exponential only in w.
"""
function nondeterministic_width(spn::SPN, query, evidence::Assignment)
    isquery, hidden = roles(spn, query, evidence)
    det = determinism_flags(spn, hidden)
    return maximum(eachindex(spn.nodes); init=0) do i
        det[i] ? 0 : count(v -> isquery[v], spn.scopes[i])
    end
end

"""
Brute-force check of Q-determinism of sum node `i`: for every assignment of the
query variables in its scope (with `evidence`, hidden variables summed out),
at most one child has positive value. Exponential; for tests only.
"""
function is_qdeterministic_bruteforce(spn::SPN, i::Int, query, evidence::Assignment)
    n = spn.nodes[i]
    n isa SumNode || return true
    isquery, _ = roles(spn, query, evidence)
    vars = [v for v in spn.scopes[i] if isquery[v]]
    vals = zeros(length(spn))
    x = copy(evidence)
    for states in Iterators.product((1:spn.card[v] for v in vars)...)
        x[vars] .= states
        upward!(vals, spn, x, falses(nvars(spn)), falses(length(spn)))
        count(c -> vals[c] > -Inf, n.children) <= 1 || return false
    end
    return true
end
