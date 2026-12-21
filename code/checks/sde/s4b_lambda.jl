# lambda1 for nu=0 vs 1e-3 from on-attractor ICs (points of stored trajectory), plus off-attractor ν=0 blow-up test
include("common.jl"); d=D("deterministic"); x=d["x"]
h=d["λ_history"]; println("stored λ1 history tail ",[round(h[i,1],sigdigits=4) for i in (100,1000,5000,10000,20000,49600)])
ics=[x[:,i] for i in (1,100_001,200_001,300_001)]
jobs=[(ν,i) for ν in (0.0,1e-3) for i in 1:4]; out=Vector{String}(undef,8)
Threads.@threads for j in 1:8; (ν,i)=jobs[j]
 so=solve(ODEProblem(ode!,ics[i],(0.0,12000.0),make_params(;ν)),Vern9();abstol=1e-10,reltol=1e-10,saveat=0.1,maxiters=10^8)
 X=Array(so)[:,4000:end]; t=so.t[4000:end]; up=t[2:end][(X[1,1:end-1].<2).&(X[1,2:end].>=2)]
 mx=[X[1,k] for k in 2:size(X,2)-1 if X[1,k]>X[1,k-1]&&X[1,k]>=X[1,k+1]&&X[1,k]>0.5]
 λ,_=lyapunov_spectrum(make_params(;ν);tspan=(0.0,12000.0),u0=ics[i],dt_reortho=1.0,transient=400.0,abstol=1e-10,reltol=1e-10)
 out[j]="nu=$ν ic$i $(so.retcode) lambda=$(round.(sort(λ;rev=true),digits=5)) std=$(round.(std(X,dims=2)[:],digits=3)) x1 $(round.(extrema(X[1,:]),digits=3)) x2 $(round.(extrema(X[2,:]),digits=3)) x3 $(round.(extrema(X[3,:]),digits=3)) nev(x1>2)=$(length(up)) meanivl=$(length(up)>1 ? round(mean(diff(up)),digits=2) : NaN) npeaks>0.5=$(length(mx))"
end; foreach(println,out)
