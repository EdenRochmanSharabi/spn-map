using SPNMap
using Random
using Test

const ATOL = 1e-9

"""The SPN of Figure 1 in Conaty et al. (2017); state 2 means X = 1."""
function conaty_figure1()
    spn = SPN([2, 2])
    bern(v, p) = leaf!(spn, v, [1 - p, p])
    a = prodnode!(spn, [bern(2, 0.7), bern(1, 0.4)])
    b = prodnode!(spn, [bern(1, 0.4), bern(2, 0.2)])
    c = prodnode!(spn, [bern(2, 0.2), bern(1, 0.9)])
    sumnode!(spn, [a, b, c], [0.2, 0.5, 0.3])
    return spn
end

"""Figure 4 of Conaty et al. (2017): argmax-product beats max-product."""
function conaty_figure4()
    spn = SPN([2])
    point(p) = leaf!(spn, 1, [1 - p, p])
    sumnode!(spn, [point(1.0), point(0.0), point(0.0), point(0.0)], [5 / 16, 11 / 48, 11 / 48, 11 / 48])
    return spn
end

"""
The note's example "Argmax-product can lose to max-product": returns 0.306 where max-product finds the
optimum 0.4, so S(amap) >= S(max-product) fails one level below the root.
"""
function argmax_loses()
    spn = SPN([2, 2])
    point(v, s) = leaf!(spn, v, s == 2 ? [0.0, 1.0] : [1.0, 0.0])
    split(v) = sumnode!(spn, [point(v, 2), point(v, 1), point(v, 1), point(v, 1)], [0.4, 0.2, 0.2, 0.2])
    left = prodnode!(spn, [split(1), point(2, 2)])
    right = prodnode!(spn, [point(1, 2), split(2)])
    sumnode!(spn, [left, right], [0.51, 0.49])
    return spn
end

all_states(spn) =Iterators.product((1:k for k in spn.card)...)

function independence_number(nbrs)
    n = length(nbrs)
    best = 0
    for mask in 0:(2^n - 1)
        inset(i) = (mask >> (i - 1)) & 1 == 1
        independent = all(i -> !inset(i) || all(j -> !inset(j), nbrs[i]), 1:n)
        independent && (best = max(best, count_ones(mask)))
    end
    return best
end

function random_graph(rng, n, p)
    nbrs = [Int[] for _ in 1:n]
    for i in 1:n, j in i+1:n
        rand(rng) < p && (push!(nbrs[i], j); push!(nbrs[j], i))
    end
    return nbrs
end

with_evidence(n, pairs...) = (e = Assignment(missing, n); foreach(((v, s),) -> e[v] = s, pairs); e)

@testset "SPNMap" begin
    @testset "evaluation" begin
        spn = conaty_figure1()
        @test exp(logvalue(spn, [2, 1])) ≈ 0.4 atol = ATOL
        @test exp(logmarginal(spn, with_evidence(2, 2 => 1))) ≈ 0.7 atol = ATOL
        rng = MersenneTwister(1)
        for _ in 1:5
            spn = random_spn(rng, 6; card=3)
            @test is_smooth(spn) && is_decomposable(spn)
            total = sum(exp(logvalue(spn, collect(s))) for s in all_states(spn))
            @test total ≈ 1 atol = 1e-8
            @test exp(logmarginal(spn, Assignment(missing, 6))) ≈ 1 atol = 1e-8
        end
    end

    @testset "selective SPNs: max-product is exact (Peharz et al. 2017)" begin
        rng = MersenneTwister(2)
        for _ in 1:20
            n = 7
            spn = random_spn(rng, n; split_vars=BitSet(1:n))
            @test nondeterministic_width(spn, 1:n, Assignment(missing, n)) == 0
            @test max_product(spn, 1:n).logvalue ≈ brute_force_map(spn, 1:n).logvalue atol = ATOL
        end
    end

    @testset "Q-determinism: exact marginal MAP in one pass" begin
        rng = MersenneTwister(3)
        n, Q = 8, [1, 2, 3, 4, 5]
        for _ in 1:20
            spn = random_spn(rng, n; split_vars=BitSet(Q))
            e = with_evidence(n, 6 => rand(rng, 1:2))
            @test nondeterministic_width(spn, Q, e) == 0
            @test max_product(spn, Q, e).logvalue ≈ brute_force_map(spn, Q, e).logvalue atol = ATOL
            sums = [i for (i, nd) in enumerate(spn.nodes) if nd isa SumNode && !isempty(intersect(spn.scopes[i], Q))]
            @test all(i -> is_qdeterministic_bruteforce(spn, i, Q, e), sums)
        end
    end

    @testset "selective is not Q-deterministic" begin
        rng = MersenneTwister(4)
        n = 6
        spn = random_spn(rng, n; split_vars=BitSet([6]))
        root_sum = length(spn.nodes)
        @test !is_qdeterministic_bruteforce(spn, root_sum, 1:5, Assignment(missing, n))
        @test nondeterministic_width(spn, 1:5, Assignment(missing, n)) == 5
    end

    @testset "argmax-product against max-product (Conaty et al. 2017, Thm. 5)" begin
        spn = conaty_figure4()
        @test exp(max_product(spn, [1]).logvalue) ≈ 5 / 16 atol = ATOL
        @test exp(argmax_product(spn, [1]).logvalue) ≈ 11 / 16 atol = ATOL
        spn = argmax_loses()
        @test exp(max_product(spn, 1:2).logvalue) ≈ 0.4 atol = ATOL
        @test exp(argmax_product(spn, 1:2).logvalue) ≈ 0.51 * 0.6 atol = ATOL
        @test exp(brute_force_map(spn, 1:2).logvalue) ≈ 0.4 atol = ATOL
    end

    @testset "upper bound is valid, exact when V is empty" begin
        rng = MersenneTwister(6)
        for _ in 1:30
            spn = random_spn(rng, 7)
            Q, e = [1, 2, 3, 4], with_evidence(7, 5 => 2)
            @test upper_bound(spn, Q, e) >= brute_force_map(spn, Q, e).logvalue - ATOL
        end
        spn = random_spn(rng, 7; split_vars=BitSet(1:7))
        @test upper_bound(spn, 1:7) ≈ brute_force_map(spn, 1:7).logvalue atol = ATOL
    end

    @testset "branch and bound matches brute force" begin
        rng = MersenneTwister(7)
        for trial in 1:40
            n = 8
            split = trial % 2 == 0 ? BitSet(rand(rng, 1:n, 4)) : BitSet()
            spn = random_spn(rng, n; card=rand(rng, 2:3), split_vars=split)
            Q = randperm(rng, n)[1:6]
            hid_or_ev = setdiff(1:n, Q)
            e = with_evidence(n, first(hid_or_ev) => 1)
            exact = brute_force_map(spn, Q, e).logvalue
            for r in (branch_and_bound(spn, Q, e), island_map(spn, Q, e))
                @test r.logvalue ≈ exact atol = ATOL
                @test logmarginal(spn, r.x) ≈ r.logvalue atol = ATOL
            end
        end
    end

    @testset "islands: exact and exponential only in the width" begin
        rng = MersenneTwister(8)
        n, none = 12, Assignment(missing, 12)
        for _ in 1:10
            spn = random_spn(rng, n; split_vars=BitSet(1:9))
            @test nondeterministic_width(spn, 1:n, none) == 3
            islands = count(i -> spn.nodes[i] isa SumNode && isdisjoint(spn.scopes[i], 1:9), 1:length(spn))
            r = island_map(spn, 1:n)
            @test r.nodes <= islands * 2^3
            @test r.logvalue ≈ brute_force_map(spn, 1:n).logvalue atol = ATOL
            @test nondeterministic_width(spn, 1:9, none) == 0
            @test island_map(spn, 1:9).logvalue ≈ brute_force_map(spn, 1:9).logvalue atol = ATOL
        end
    end

    @testset "maximum independent set SPN (Conaty et al. 2017, Thm. 1)" begin
        rng = MersenneTwister(9)
        for _ in 1:5
            n = 8
            nbrs = random_graph(rng, n, 0.3)
            spn = mis_spn(nbrs)
            c = sum(2.0^(n - length(nbrs[i]) - 1) for i in 1:n)
            @test exp(brute_force_map(spn, 1:n).logvalue) ≈ independence_number(nbrs) / c atol = ATOL
            @test exp(branch_and_bound(spn, 1:n).logvalue) ≈ independence_number(nbrs) / c atol = ATOL
        end
    end

    @testset "input validation" begin
        spn = SPN([2])
        @test_throws ArgumentError leaf!(spn, 1, [1.0])
        @test_throws ArgumentError prodnode!(spn, [3])
        l = leaf!(spn, 1, [0.5, 0.5])
        @test_throws ArgumentError max_product(spn, [1], Assignment([1]))
    end
end
