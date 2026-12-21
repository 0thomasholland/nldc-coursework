include("lib.jl")
e=load(R*"/data/event_forecast.jld2"); g=grid(50); to=e["t_obs_all"]; T=e["future_event_times"][end]+5
println("map times/info"); M=Dict{Float64,FMap}()
L=T-to[end]; nf=ceil(Int,L); last_dt=L-(nf-1)
for dt in (0.4,2.0,10/3,1.0,5.0,6.4,16.0,last_dt); tt=@elapsed M[dt]=fmap(g,dt); println(round(dt,digits=2)," ",round(tt,digits=1),"s ",M[dt].info); end
println("fwd .4 ",fmap(g,.4;fwd=true).info)
# exactness vs predict_step!
q=gaussian_prior(g...,[0.,0,0],1.5); r=similar(q); predict_step!(r,q,g...,P0,10/3); r2=similar(q); s=push!t(r2,q,M[10/3]); r2./=sum(r2)*grid_volume(g...); println("cached vs predict_step! max rel diff ",maximum(abs.(r.-r2))/maximum(r))
println("apply time ",@elapsed push!t(r2,q,M[10/3])," serial ",@elapsed push!s(r2,q,M[10/3]))
# reproduce saved ODE forecast
for (c,sd) in (("ode",42),("sde",43),("sde_x23",44))
 rng=MersenneTwister(sd)
 if c=="ode"; xt=t->xdet[:,nearest_idx(tdet,t)] else
  pr=SDEProblem(ode!,c=="sde" ? sde_diffusion! : sde_diffusion_x23!,xdet[:,nearest_idx(tdet,to[1]-2)],(to[1]-2,T+5.),make_params(σ=.01,ν=1e-3);noise_rate_prototype=zeros(3))
  S=solve(pr,EulerHeun();dt=5e-4,saveat=.1,verbose=false,rng=MersenneTwister(c=="sde" ? 123 : 4566)); xt=t->S.u[nearest_idx(S.t,t)] end
 y=[xt(t)[1] for t in to] .+ 0.05 .* randn(rng,length(to))
 p=copy(q); p2=similar(p); masses=Float64[]
 for n in eachindex(to); for _ in 1:(n==1 ? 1 : 3); s0=sum(p); push!(masses,push!t(p2,p,M[n==1 ? 2.0 : 10/3])/s0); p,p2=p2,p; p./=sum(p); end; bayes!(p,g[1],y[n],.05); end
 jldsave(OUT*"/post_$c.jld2";p=p,y=y,xT=xt(to[end]))
 m=Float64[];s=Float64[];mf=Float64[]
 for k in 1:nf; push!(mf,push!t(p2,p,M[k==nf ? last_dt : 1.0])/sum(p)); p,p2=p2,p; p./=sum(p); a,b=moments1(p,g[1]); push!(m,a);push!(s,b); end
 x=e[c*"_x1_true_forecast"]
 println("$c max |mean-saved| ",maximum(abs.(m.-e[c*"_mean_x1_forecast"]))," std ",maximum(abs.(s.-e[c*"_std_x1_forecast"]))," ",horizons(m,s,x))
 println("  raw mass ratio per step: assim(3.33) mean ",mean(masses)," range ",extrema(masses)," | forecast(1.0) range ",extrema(mf)," cumulative ",prod(mf))
end
