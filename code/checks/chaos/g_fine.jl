include("lib.jl")
x=load(D*"deterministic.jld2")["x"]; ks=0.8543:0.00001:0.8546; o=zeros(length(ks),3)
Threads.@threads for i in eachindex(ks); for j in 1:3; r=lam1(make_params(κ_prime=ks[i]),x[:,1+150000*(j-1)],50000.0;Ttr=10000.0); o[i,j]=r[2]==:ok ? mean(r[1])/2 : NaN;end;end
for i in eachindex(ks); @printf("%.5f %9.6f %9.6f %9.6f\n",ks[i],o[i,:]...);end
