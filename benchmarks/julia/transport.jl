# Use the same Float64 fixtures, batch size, and sample count as transport_bench.
using BenchmarkTools, LinearAlgebra, Manifolds, Statistics
BLAS.set_num_threads(1)
quartiles(t) = quantile(t.times, [0.25, 0.5, 0.75])

function bench(line)
    fields = split(line)
    n = parse(Int, fields[1])
    x = parse.(Float64, fields[2:end])
    @assert length(x) == 3n
    p, q, v = x[1:n], x[n+1:2n], x[2n+1:3n]
    m = Sphere(n-1)
    y = similar(v)
    t = parallel_transport_to(m, p, v, q)
    for round in 0:4
        a = @benchmark parallel_transport_to($m, $p, $v, $q) samples=201 evals=32768 seconds=60
        b = @benchmark parallel_transport_to!($m, $y, $p, $v, $q) samples=201 evals=32768 seconds=60
        @assert length(a.times) == length(b.times) == 201
        @assert norm(t-y) < 1e-12
        println("timing $n $round $(quartiles(a)) $(quartiles(b))")
    end
    println("values $n $t $y")
end

foreach(bench, eachline(stdin))
for k in 0:8
    gap = 10.0^(-k)
    q = [-cos(gap), sin(gap), 0.0]
    expected = [-0.6sin(gap), -0.6cos(gap), 0.8]
    t = parallel_transport_to(Sphere(2), [1.,0.,0.], [0.,0.6,0.8], q)
    println("gap $gap $(norm(t-expected)) $(abs(dot(t,q)))")
end
