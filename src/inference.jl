"""
Result of a MAP solver: `x` extends the evidence with a state for every query
variable, `logvalue` is log S(q, e) with the hidden variables summed out, and
`nodes` counts the search nodes expanded (1 for one-pass methods).
"""
struct MAPResult
    x::Assignment
    logvalue::Float64
    nodes::Int
end

"""Query mask and hidden mask: hidden variables are neither query nor evidence."""
function roles(spn::SPN, query, evidence::Assignment)
    isquery = falses(nvars(spn))
    isquery[collect(query)] .= true
    any(v -> isquery[v] && !ismissing(evidence[v]), 1:nvars(spn)) &&
        throw(ArgumentError("a query variable is also given as evidence"))
    hidden = .!isquery .& ismissing.(evidence)
    return isquery, hidden
end

"""
Upward pass in log space. A leaf of an assigned variable returns its log-probability
at `x`; a leaf of an unassigned variable is maximised if `maxvar[v]`, else summed out.
Sum node `i` takes the weighted maximum of its children if `maxsum[i]`, else the
weighted sum. Fills `vals[1:upto]` and returns `vals`.
"""
function upward!(vals::Vector{Float64}, spn::SPN, x::Assignment,
                 maxvar::BitVector, maxsum::BitVector; upto::Int=length(spn))
    for i in 1:upto
        vals[i] = node_value(spn.nodes[i], i, vals, x, maxvar, maxsum)
    end
    return vals
end

function node_value(n::Leaf, _, _, x, maxvar, _)
    s = x[n.var]
    ismissing(s) || return n.logp[s]
    return maxvar[n.var] ? maximum(n.logp) : logsumexp(n.logp)
end

node_value(n::ProdNode, _, vals, _, _, _) = sum(c -> vals[c], n.children)

function node_value(n::SumNode, i, vals, _, _, maxsum)
    terms = (lw + vals[c] for (c, lw) in zip(n.children, n.logw))
    return maxsum[i] ? maximum(terms) : logsumexp(terms)
end

"""log S(x) for a partial assignment `x`; unassigned variables are summed out."""
function logmarginal(spn::SPN, x::Assignment)
    vals = zeros(length(spn))
    upward!(vals, spn, x, falses(nvars(spn)), falses(length(spn)))
    return vals[end]
end

"""log S(x) for a complete assignment given as integer states."""
logvalue(spn::SPN, x::AbstractVector{<:Integer}) = logmarginal(spn, Assignment(x))

"""Per-node flag: the scope contains a query variable that `x` leaves unassigned."""
function free_flags(spn::SPN, isquery::BitVector, x::Assignment)
    hasfree = falses(length(spn))
    for (i, n) in enumerate(spn.nodes)
        hasfree[i] = n isa Leaf ? isquery[n.var] && ismissing(x[n.var]) :
                     any(c -> hasfree[c], n.children)
    end
    return hasfree
end

"""
Viterbi-style top-down pass: fill the free query variables of `x` by following the
maximising child of every maximised sum node, as in Peharz et al. (2017).
Assumes every sum node with a free query variable was maximised in `vals`, except
the nodes in `solved`, whose best assignment is copied instead.
"""
function decode!(x::Assignment, spn::SPN, vals, hasfree::BitVector,
                 solved::Dict{Int,Assignment}=Dict{Int,Assignment}())
    visited = falses(length(spn))
    stack = [root(spn)]
    while !isempty(stack)
        i = pop!(stack)
        (visited[i] || !hasfree[i]) && continue
        visited[i] = true
        n = spn.nodes[i]
        if haskey(solved, i)
            foreach(v -> ismissing(x[v]) && (x[v] = solved[i][v]), spn.scopes[i])
        elseif n isa Leaf
            x[n.var] = argmax(n.logp)
        elseif n isa ProdNode
            append!(stack, n.children)
        else
            k = argmax([lw + vals[c] for (c, lw) in zip(n.children, n.logw)])
            push!(stack, n.children[k])
        end
    end
    return x
end

"""
Max-product (best induced tree): replace every sum node that contains a free query
variable by a max node, then decode. Linear time; exact for Q-deterministic SPNs
(selective SPNs when there are no hidden variables), a lower bound in general.
"""
function max_product(spn::SPN, query, evidence::Assignment=unassigned(spn))
    isquery, _ = roles(spn, query, evidence)
    hasfree = free_flags(spn, isquery, evidence)
    vals = upward!(zeros(length(spn)), spn, evidence, isquery, hasfree)
    x = decode!(copy(evidence), spn, vals, hasfree)
    return MAPResult(x, logmarginal(spn, x), 1)
end

"""
Argmax-product of Conaty, Mauá and de Campos (2017): every sum node keeps the
candidate of its children that scores best on the sum node itself. Quadratic time;
assumes a smooth SPN. Not always at least as good as max-product (note, example "Argmax-product can lose to max-product").
"""
function argmax_product(spn::SPN, query, evidence::Assignment=unassigned(spn))
    isquery, _ = roles(spn, query, evidence)
    hasfree = free_flags(spn, isquery, evidence)
    cand = Vector{Assignment}(undef, length(spn))
    vals = zeros(length(spn))
    nomax = falses(nvars(spn)), falses(length(spn))
    for (i, n) in enumerate(spn.nodes)
        if !hasfree[i]
            cand[i] = evidence
        elseif n isa Leaf
            cand[i] = copy(evidence)
            cand[i][n.var] = argmax(n.logp)
        elseif n isa ProdNode
            cand[i] = copy(evidence)
            for c in n.children, v in spn.scopes[c]
                cand[i][v] = cand[c][v]
            end
        else
            best = argmax(n.children) do c
                upward!(vals, spn, cand[c], nomax...; upto=i)
                vals[i]
            end
            cand[i] = cand[best]
        end
    end
    x = cand[root(spn)]
    return MAPResult(x, logmarginal(spn, x), 1)
end

"""Exact MAP by enumerating every assignment of the query variables."""
function brute_force_map(spn::SPN, query, evidence::Assignment=unassigned(spn))
    roles(spn, query, evidence)
    vars = collect(query)
    best = MAPResult(evidence, -Inf, 0)
    x = copy(evidence)
    for states in Iterators.product((1:spn.card[v] for v in vars)...)
        x[vars] .= states
        lv = logmarginal(spn, x)
        lv > best.logvalue && (best = MAPResult(copy(x), lv, 0))
    end
    return best
end

"""
Upper bound on log max_q S(q, e) (Huang, Chavira and Darwiche 2006; Choi, Friedman
and Van den Broeck 2022, Alg. 1): maximise at sum nodes certified deterministic,
sum at the others. Exact when no undetermined sum node has a free query variable.
"""
function upper_bound(spn::SPN, query, evidence::Assignment=unassigned(spn))
    isquery, hidden = roles(spn, query, evidence)
    det = determinism_flags(spn, hidden)
    hasfree = free_flags(spn, isquery, evidence)
    vals = upward!(zeros(length(spn)), spn, evidence, isquery, BitVector(hasfree .& det))
    return vals[end]
end
