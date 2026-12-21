include("lib.jl")
x=load(D*"deterministic.jld2")["x"]; att=x[:,1000]
function row(kp,ν,T); p=make_params(κ_prime=kp,ν=ν); r=lam1(p,att,T;Ttr=5000.0)
 # distinct maxima (interpolated by dense event) on last 4000
 s=solve(ODEProblem(ode_static,SVector{3}(r[4][1],r[4][2],r[4][3]),(0.,8000.),p),Vern9();abstol=1e-10,reltol=1e-10,saveat=0.01,callback=CB,verbose=false)
 pk=[s.u[i][1] for i in 2:length(s.u)-1 if s.u[i][1]>s.u[i-1][1]&&s.u[i][1]>=s.u[i+1][1]]
 (isempty(r[1]) ? NaN : mean(r[1])/2,bse(r[1],2.0),r[2],r[3],length(unique(round.(pk,digits=3))),length(pk),isempty(pk) ? NaN : maximum(pk));end
js=vcat([(k,0.0) for k in 0.85160:0.00005:0.8518],[(k,0.0) for k in 0.8538:0.00005:0.85525],[(k,1e-3) for k in vcat(0.80:0.005:0.835,0.836:0.001:0.856)],[(0.8544,ν) for ν in (1e-5,1e-4,3e-4)])
out=Vector{Any}(undef,length(js)); Threads.@threads :dynamic for i in eachindex(js); out[i]=row(js[i]...,js[i][2]==0 ? 60000.0 : 30000.0);end
for i in eachindex(js); @printf("κ'=%.5f ν=%.0e λ1=%9.6f se %.6f %s t=%.0f distinct maxima %d of %d peak %.4f\n",js[i]...,out[i]...);end
r=out[findfirst(==((0.8544,1e-4)),js)]
