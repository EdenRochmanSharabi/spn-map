# Usage: julia --project experiments/run.jl
# Writes per-instance CSVs and LaTeX tables to results/ and prints the summary.
using SPNMap, Random, Printf, Statistics

const OUT = normpath(joinpath(@__DIR__, "..", "results"))
const SEED = 20261201
const TOL = 1e-9
const INSTANCES = 20

"""Run `f` and return its result with the wall time in milliseconds."""
function timed(f)
    t = time_ns()
    r = f()
    return r, (time_ns() - t) / 1e6
end

function record!(rows, setting, n, spn, method, r, ms, exact)
    push!(rows, (; setting, n, size=length(spn), method, gap=exact - r.logvalue, ms, nodes=r.nodes))
end

"""Approximate methods and branch and bound against the brute-force optimum."""
function random_experiment(rng)
    rows = []
    for n in (10, 14, 18), setting in ("MPE", "MMAP")
        for _ in 1:INSTANCES
            spn = random_spn(rng, n)
            Q = setting == "MPE" ? collect(1:n) : collect(1:n÷2)
            exact, ms = timed(() -> brute_force_map(spn, Q))
            record!(rows, setting, n, spn, "brute force", exact, ms, exact.logvalue)
            for (name, solver) in METHODS
                r, ms = timed(() -> solver(spn, Q))
                record!(rows, setting, n, spn, name, r, ms, exact.logvalue)
            end
        end
    end
    return rows
end

const METHODS = [("max-product", max_product), ("argmax-product", argmax_product),
                 ("branch and bound", branch_and_bound)]

"""SPNs whose non-deterministic sum nodes range over k query variables."""
function island_experiment(rng; n=30)
    rows = []
    for k in 0:2:12, _ in 1:INSTANCES
        spn = random_spn(rng, n; split_vars=BitSet(1:n-k))
        width = nondeterministic_width(spn, 1:n, Assignment(missing, n))
        exact, ms = timed(() -> island_map(spn, 1:n))
        push!(rows, (; k, width, size=length(spn), method="island", gap=0.0, ms, nodes=exact.nodes))
        for (name, solver) in METHODS
            r, ms = timed(() -> solver(spn, 1:n))
            push!(rows, (; k, width, size=length(spn), method=name, gap=exact.logvalue - r.logvalue, ms, nodes=r.nodes))
        end
    end
    return rows
end

"""Maximum independent set SPNs of Conaty et al. (2017): hard instances."""
function mis_experiment(rng)
    rows = []
    for n in (10, 15, 20), _ in 1:INSTANCES
        nbrs = [Int[] for _ in 1:n]
        for i in 1:n, j in i+1:n
            rand(rng) < 0.3 && (push!(nbrs[i], j); push!(nbrs[j], i))
        end
        spn = mis_spn(nbrs)
        exact, ms = timed(() -> branch_and_bound(spn, 1:n))
        record!(rows, "MIS", n, spn, "branch and bound", exact, ms, exact.logvalue)
        for (name, solver) in METHODS[1:2]
            r, ms = timed(() -> solver(spn, 1:n))
            record!(rows, "MIS", n, spn, name, r, ms, exact.logvalue)
        end
    end
    return rows
end

function write_csv(path, rows)
    cols = keys(first(rows))
    open(path, "w") do io
        println(io, join(cols, ","))
        foreach(r -> println(io, join((r[c] for c in cols), ",")), rows)
    end
end

"""One summary line per group: exact fraction, mean/max log-gap, median time."""
function summarize(rows, keyfields)
    groups = unique(map(r -> Tuple(r[f] for f in keyfields), rows))
    return map(groups) do g
        sel = filter(r -> Tuple(r[f] for f in keyfields) == g, rows)
        gaps = [r.gap for r in sel]
        stats = (; count=length(sel), exact=mean(gaps .<= TOL), meangap=mean(gaps),
                 maxgap=maximum(gaps), ms=median([r.ms for r in sel]),
                 nodes=median([r.nodes for r in sel]), size=median([r.size for r in sel]))
        merge(NamedTuple{keyfields}(g), stats)
    end
end

function print_table(io, summary, keyfields; latex=false)
    sep, eol = latex ? (" & ", " \\\\") : (" | ", "")
    for s in summary
        keys_txt = join((string(s[f]) for f in keyfields), sep)
        @printf(io, "%s%s%d%s%.2f%s%.2e%s%.2e%s%.3g%s%.0f%s\n", keys_txt, sep, s.count, sep, s.exact,
                sep, s.meangap, sep, s.maxgap, sep, s.ms, sep, s.nodes, eol)
    end
end

const STAT_HEADER = ["inst.", "exact", "mean gap", "max gap", "ms", "nodes"]

header(keyfields) = [collect(string.(keyfields)); STAT_HEADER]

"""Complete booktabs tabular, so the note can `\\input` it outside any table body."""
function write_latex_table(path, summary, keyfields)
    open(path, "w") do io
        println(io, "\\begin{tabular}{", "l"^length(keyfields), "r"^length(STAT_HEADER), "}\\toprule")
        println(io, join(header(keyfields), " & "), " \\\\\\midrule")
        print_table(io, summary, keyfields; latex=true)
        println(io, "\\bottomrule\\end{tabular}")
    end
end

function report(name, rows, keyfields)
    write_csv(joinpath(OUT, "$name.csv"), rows)
    summary = summarize(rows, keyfields)
    write_csv(joinpath(OUT, "$(name)_summary.csv"), summary)
    write_latex_table(joinpath(OUT, "$(name)_table.tex"), summary, keyfields)
    println("\n## $name: ", join(header(keyfields), " | "))
    print_table(stdout, summary, keyfields)
end

"""Median time per k and method, one column per method (read by the note's figure)."""
function write_island_figure_data(rows)
    methods = ["island", "branch and bound", "max-product", "argmax-product"]
    open(joinpath(OUT, "islands_time.dat"), "w") do io
        println(io, "k island bnb maxproduct argmaxproduct")
        for k in sort(unique(r.k for r in rows))
            ms = [median([r.ms for r in rows if r.k == k && r.method == m]) for m in methods]
            println(io, k, " ", join(ms, " "))
        end
    end
end

"""Instances where argmax-product is strictly worse / better than max-product."""
function amap_vs_mp(rows)
    gaps(m) = [r.gap for r in rows if r.method == m]
    pairs = zip(gaps("max-product"), gaps("argmax-product"))
    worse = count(((mp, am),) -> am > mp + TOL, pairs)
    better = count(((mp, am),) -> am < mp - TOL, pairs)
    return (; worse, better, total=length(pairs))
end

function write_amap_vs_mp(experiments)
    open(joinpath(OUT, "amap_vs_mp.tex"), "w") do io
        for (name, rows) in experiments
            c = amap_vs_mp(rows)
            println("argmax-product vs max-product ($name): worse=$(c.worse) better=$(c.better) of $(c.total)")
            println(io, "\\newcommand{\\amap$(name)}{$(c.worse) worse and $(c.better) better out of $(c.total)}")
        end
    end
end

function main()
    mkpath(OUT)
    rng = MersenneTwister(SEED)
    warm = random_spn(rng, 6)
    foreach(((_, f),) -> f(warm, 1:6), METHODS)
    island_map(warm, 1:6)
    brute_force_map(warm, 1:6)
    random = random_experiment(rng)
    report("random", random, (:setting, :n, :method))
    islands = island_experiment(rng)
    report("islands", islands, (:k, :width, :method))
    write_island_figure_data(islands)
    mis = mis_experiment(rng)
    report("mis", mis, (:n, :method))
    write_amap_vs_mp(["random" => random, "islands" => islands, "mis" => mis])
    println("\nseed=$SEED instances_per_cell=$INSTANCES gap=log S(x*) - log S(x); results in $OUT")
end

main()
