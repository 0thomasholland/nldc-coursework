include("lib.jl")
x=load(D*"deterministic.jld2")["x"]; att=x[:,1000]
ks=sort(unique(round.(vcat(0.80:0.005:0.85,0.8500:0.0002:0.8620,0.863:0.001:0.88,0.885:0.005:1.0),digits=5)))
R1=Vector{Any}(undef,length(ks)); R2=similar(R1)
Threads.@threads :dynamic for i in eachindex(ks)
  p=make_params(κ_prime=ks[i]); R1[i]=lam1(p,[0.05,0.,0.],50000.0); R2[i]=lam1(p,att,50000.0)
end
println("κ'  | from u0: λ1 se status t | from attractor state of 0.8544")
for i in eachindex(ks); @printf("%.4f ",ks[i]); for r in (R1[i],R2[i]); @printf("| %9.6f %8.6f %s %.0f ",isempty(r[1]) ? NaN : mean(r[1])/2,bse(r[1],2.0),r[2],r[3]);end;println();end
