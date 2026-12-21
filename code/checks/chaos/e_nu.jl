include("lib.jl")
x=load(D*"deterministic.jld2")["x"]
# full spectrum with the repo's own function, ν=1e-3, parameters of all SDE runs with σ=0
for (ν,u) in ((1e-3,[0.05,0.,0.]),(1e-3,x[:,1]),(1e-3,x[:,200001]),(3e-5,x[:,1]),(5e-5,x[:,1])); l,_=lyapunov_spectrum(make_params(ν=ν);tspan=(0.,20000.),u0=u,transient=4000.0,abstol=1e-10,reltol=1e-10); println("ν=$ν u0=$(round.(u,digits=2)) λ=",round.(l,digits=6)," D_KY ",kaplan_yorke_dim(sort(l,rev=true)));end
s=solve(ODEProblem(ode!,[0.05,0.,0.],(0.,20000.),make_params(ν=1e-3)),Vern9();abstol=1e-10,reltol=1e-10,saveat=0.01)
pk=[(s.t[i],s.u[i][1]) for i in 1500000:length(s)-1 if s.u[i][1]>s.u[i-1][1]&&s.u[i][1]>=s.u[i+1][1]]; println("ν=1e-3 last maxima ",pk[end-7:end]," period ",pk[end][1]-pk[end-2][1])
P=pk[end][1]-pk[end-2][1]; println("|x(T)-x(T-n*P)| : ",[norm(s(19900.0)-s(19900.0-n*P)) for n in (1,10,40)])
# start distances: how many t.u. for ν=1e-3 from the ν=0 attractor point to agree with the cycle
# blow-up check, implicit solver
p=make_params(); a=Int[];b=Int[]; ta=Float64[]
for i in 1:60; rng=MersenneTwister(i); u=x[:,1+300*(i-1)]+0.05*randn(rng,3)
 s1=solve(ODEProblem(ode!,u,(0.,1600.),p),Vern9();abstol=1e-10,reltol=1e-10,save_everystep=false,verbose=false); s2=solve(ODEProblem(ode!,u,(0.,1600.),p),Rodas5P();abstol=1e-10,reltol=1e-10,save_everystep=false,verbose=false)
 push!(a,s1.t[end]<1599);push!(b,s2.t[end]<1599); a[end]==1&&push!(ta,s1.t[end]-s2.t[end]);end
println("blow-ups Vern9 ",sum(a)," Rodas5P ",sum(b)," agree ",sum(a.==b),"/60, max blow-up time difference ",maximum(abs,ta))
# blow-up time quantiles by δ, and same twins with ν=1e-3
for δ in (0.05,0.01,0.003,0.001),ν in (0.0,1e-3); q=make_params(ν=ν); te=Float64[];mx=Float64[]
 for i in 1:600; u=SVector{3}(x[:,1+800*(i-1)])+δ*randn(MersenneTwister(i),SVector{3,Float64}); m=Ref(-9.);cb=DiscreteCallback((u,t,g)->(m[]=max(m[],u[1]);u[1]>XB),terminate!,save_positions=(false,false)); s1=solve(ODEProblem(ode_static,u,(0.,1600.),q),Vern9();abstol=1e-9,reltol=1e-9,save_everystep=false,callback=cb,verbose=false); push!(te,s1.t[end]);push!(mx,m[]);end
 b=filter(<(1599),te); println("δ=$δ ν=$ν blown ",length(b)/600," median blow-up t ",isempty(b) ? NaN : median(b)," within one cycle ",count(<(80),b)/600," frac peak x1>4: ",mean(mx.>4));end
# d2 windows
d=load(D*"deterministic.jld2"); le=d["logε_tw"];lc=d["logC_tw"]
sl(i,j)=SpringSlider._linfit_slope(le[i:j],lc[i:j]); r2(i,j)=SpringSlider._linfit_stats(le[i:j],lc[i:j])[2]
println("SE chosen ",SpringSlider._linfit_slope_se(le[17:28],lc[17:28]))
for (i,j) in ((2,8),(2,14),(6,14),(8,16),(10,20),(15,28),(17,28),(17,22),(19,28),(20,24),(22,27),(23,31),(26,31)); @printf("points %d:%d eps %.4f-%.4f d2=%.3f R2=%.4f\n",i,j,10^le[i],10^le[j],sl(i,j),r2(i,j));end
w=[sl(i,i+7) for i in 1:23]; println("all 8-pt windows ε<0.55 range ",extrema(w[1:21])); w2=[sl(i,j) for i in 15:28 for j in i+4:28]; println("all ≥5-pt windows inside code C gate: range ",extrema(w2)," n ",length(w2))
