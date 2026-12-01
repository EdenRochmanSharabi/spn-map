"""Categorical input distribution of variable `var`, stored as log-probabilities."""
struct Leaf
    var::Int
    logp::Vector{Float64}
end

"""Weighted sum node: `logw[k]` is the log-weight of the edge to `children[k]`."""
struct SumNode
    children::Vector{Int}
    logw::Vector{Float64}
end

struct ProdNode
    children::Vector{Int}
end

const Node = Union{Leaf,SumNode,ProdNode}

"""
(Partial) assignment to the variables: `x[v]` is a state in `1:card[v]`,
or `missing` when variable `v` is not assigned.
"""
const Assignment = Vector{Union{Missing,Int}}

"""
Sum-product network over categorical variables `1:length(card)`.
Nodes are stored children-first, so node `i` only points to nodes `< i`
and the last node is the root.
"""
struct SPN
    card::Vector{Int}
    nodes::Vector{Node}
    scopes::Vector{BitSet}
end

SPN(card::Vector{Int}) = SPN(card, Node[], BitSet[])

nvars(spn::SPN) = length(spn.card)
root(spn::SPN) = length(spn.nodes)
Base.length(spn::SPN) = length(spn.nodes)
unassigned(spn::SPN) = Assignment(missing, nvars(spn))

"""Append `node` (its children must already be in `spn`) and return its index."""
function add!(spn::SPN, node::Node)
    check_node(spn, node)
    push!(spn.nodes, node)
    push!(spn.scopes, node_scope(spn, node))
    return length(spn.nodes)
end

function check_node(spn::SPN, n::Leaf)
    length(n.logp) == spn.card[n.var] || throw(ArgumentError("leaf of var $(n.var) has wrong size"))
end

function check_node(spn::SPN, n::Union{SumNode,ProdNode})
    isempty(n.children) && throw(ArgumentError("internal node without children"))
    all(c -> 1 <= c <= length(spn.nodes), n.children) ||
        throw(ArgumentError("children must be added before their parent"))
    n isa SumNode && length(n.logw) != length(n.children) &&
        throw(ArgumentError("one weight per child is required"))
end

node_scope(::SPN, n::Leaf) = BitSet(n.var)
node_scope(spn::SPN, n::Union{SumNode,ProdNode}) = mapreduce(c -> spn.scopes[c], union, n.children)

leaf!(spn::SPN, var::Int, probs::AbstractVector{<:Real}) = add!(spn, Leaf(var, log.(probs)))
sumnode!(spn::SPN, children::Vector{Int}, weights::AbstractVector{<:Real}) =
    add!(spn, SumNode(children, log.(weights)))
prodnode!(spn::SPN, children::Vector{Int}) = add!(spn, ProdNode(children))

function logsumexp(xs)
    m = maximum(xs)
    m == -Inf && return -Inf
    return m + log(sum(x -> exp(x - m), xs))
end
