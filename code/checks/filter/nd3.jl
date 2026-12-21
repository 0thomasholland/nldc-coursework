include("lib.jl")
det=JLD2.load(R*"/data/predictability.jld2"); mu=det["μ_init"]; N=1500; rng=MersenneTwister(5)
function divint(u,T); s=solve(ODEProblem(aug_forward_static,SVector(u[1],u[2],u[3],0.),(0.,T),P0),Tsit5();abstol=1e-7,reltol=1e-7,saveat=5.0,verbose=false); s.retcode==ReturnCode.Success ? [v[4] for v in s.u] : nothing; end
D=filter(!isnothing,[divint(mu .+ 0.05 .* randn(rng,3),175.) for _ in 1:N]); m=mean(D); ev=det["entropy_vals"]
println("survivors ",length(D),"  (t, exact dH, grid dH) ",[(5(k-1),round(m[k],digits=2),round(ev[k]-ev[1],digits=2)) for k in 1:3:36])
println("mean div f on attractor ",mean(trace_jac(xdet[:,c],P0) for c in 1:7:size(xdet,2)))
# forecast from the three saved posteriors: particles (ODE nu=0) versus grid versus sub-step count
g=grid(50); h=step.(g); e=load(R*"/data/event_forecast.jld2")
function parts(p,N); c=cumsum(vec(p)); [begin q=searchsortedfirst(c,rand(rng)*c[end]); k=(q-1)÷2500+1; r=(q-1)%2500; SVector(g[1][r%50+1]+h[1]*(rand(rng)-rand(rng)),g[2][r÷50+1]+h[2]*(rand(rng)-rand(rng)),g[3][k]+h[3]*(rand(rng)-rand(rng))) end for _ in 1:N]; end
Md=Dict(dt=>fmap(g,dt) for dt in (.2,1.0,5.0,10.0))
for c in ("ode","sde","sde_x23"); d=load(OUT*"/post_$c.jld2"); p0=d["p"]; x=e[c*"_x1_true_forecast"]; xT=d["xT"]
 a,b=posterior_mean_var(p0./(sum(p0)*prod(h)),g...); println("== $c posterior at T: mean ",round.(a,digits=3)," sd ",round.(sqrt.(b),digits=3)," truth ",round.(xT,digits=3)," cells95 ",(s=sort(vec(p0),rev=true);findfirst(cumsum(s).>=.95sum(s))))
 U=parts(p0,3000); A=fill(NaN,475,3000); Threads.@threads for q in 1:3000; local sol3=solve(ODEProblem(ode_static,U[q],(0.,475.),P0),Tsit5();abstol=1e-7,reltol=1e-7,saveat=1.0,verbose=false); sol3.retcode==ReturnCode.Success && (for k in 1:475; A[k,q]=sol3.u[k+1][1]; end); end
 ok=.!isnan.(A[1,:]).&.!isnan.(A[end,:]); A=A[:,ok]; m1=vec(mean(A,dims=2)); s1=vec(std(A,dims=2)); println("  particles ok ",sum(ok)," horizons ",horizons(m1,s1,x)," sd at 5,10,20,40,80,160,300,475 ",round.(s1[[5,10,20,40,80,160,300,475]],digits=3))
 for (dt,k) in ((.2,5),(1.0,1),(5.0,0),(10.0,0)); p=copy(p0);q=similar(p);mm=Float64[];ss=Float64[];cu=0.
  T=1.0*(dt>1 ? dt : 1); for i in 1:round(Int,475/T); for _ in 1:max(k,1); s=push!t(q,p,Md[dt]); cu+=log(s/sum(p)); p,q=q,p; p./=s; end; u,v=moments1(p,g[1]); push!(mm,u);push!(ss,v); end
  tt=round.(Int,T.*(1:length(mm))); w=[t for t in (5,10,20,40,80,160,300,475) if t in tt]; println("  grid dt=$dt log-mass drift ",round(cu,digits=2)," sd at $w ",round.([ss[findfirst(==(t),tt)] for t in w],digits=3), dt<=1 ? horizons(mm,ss,x) : "")
  if dt==1.0; j=argmax(p); i=CartesianIndices(p)[j]; sp=sort(vec(p),rev=true); println("   grid at 475: peak node ",(g[1][i[1]],g[2][i[2]],g[3][i[3]])," cells95 ",findfirst(cumsum(sp).>=.95)); a,b=posterior_mean_var(p./prod(h),g...); println("   mean ",a," sd ",sqrt.(b)); q2=push!t(q,p,Md[1.0]); println("   L1 change per step at end ",sum(abs.(q./sum(q).-p))); end; end
end
