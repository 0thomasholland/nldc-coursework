include("lib.jl"); 
function go()
 g=grid(50); h=step.(g); e=load(R*"/data/event_forecast.jld2"); to=e["t_obs_all"]; T=e["future_event_times"][end]+5; M2=fmap(g,2.0);M3=fmap(g,10/3); bb=[extrema(xdet[k,:]) for k in 1:3]
 for (c,f,seed) in (("ode",nothing,0),("sde",sde_diffusion!,123),("sde_x23",sde_diffusion_x23!,4566))
  if f===nothing; xt=t->xdet[:,nearest_idx(tdet,t)] else
   pr=SDEProblem(ode!,f,xdet[:,nearest_idx(tdet,to[1]-2)],(to[1]-2,T+5.),make_params(σ=.01,ν=1e-3);noise_rate_prototype=zeros(3)); S=solve(pr,EulerHeun();dt=5e-4,saveat=.1,verbose=false,rng=MersenneTwister(seed)); xt=t->S.u[nearest_idx(S.t,t)]
   ts=S.t; X=reduce(hcat,S.u); og=[any(X[d,j]<g[d][1]||X[d,j]>g[d][end] for d in 1:3) for j in axes(X,2)]; oa=[any(X[d,j]<bb[d][1]||X[d,j]>bb[d][2] for d in 1:3) for j in axes(X,2)]; k=findall(og)
   println("$c truth: frac outside grid ",mean(og)," outside attractor box ",mean(oa)," exit times ",isempty(k) ? "" : (ts[k[1]],ts[k[end]])," frac outside box in assim/forecast ",mean(oa[ts.<=to[end]])," ",mean(oa[ts.>to[end]])," ranges ",[round.(extrema(X[d,:]),digits=2) for d in 1:3])
  end
  y=load(OUT*"/post_$c.jld2","y"); p=gaussian_prior(g...,[0.,0,0],1.5); q=similar(p); zz=Float64[]; cells=Int[]
  for m in 1:115; r=1.; for _ in 1:(m==1 ? 1 : 3); s=push!t(q,p,m==1 ? M2 : M3); r*=s/sum(p); p,q=q,p; p./=s; end
   mu,sd=moments1(p,g[1]); ev=sum(sum(p,dims=(2,3))[:].*exp.(-.5 .*((y[m].-g[1])./.05).^2)); bayes!(p,g[1],y[m],.05); a,b=moments1(p,g[1]); xx=xt(to[m]); push!(zz,(xx[1]-a)/b); srt=sort(vec(p),rev=true); push!(cells,findfirst(cumsum(srt).>=.95))
   pm,pv=posterior_mean_var(p./prod(h),g...); z3=(xx.-pm)./sqrt.(max.(pv,1e-300))
   (r<1e-3||ev<1e-6||maximum(abs.(z3))>5)&&println("  $c obs $m mass ratio ",round(r,sigdigits=2)," evidence ",round(ev,sigdigits=2)," prior x1 ",round.((mu,sd),digits=3)," y ",round(y[m],digits=3)," post x1 ",round.((a,b),digits=4)," true ",round.(xx,digits=2)," z(x1,x2,x3) ",round.(z3,digits=1)); end
  println("$c assim z(115): std ",std(zz[6:end])," median cells95 ",median(cells)," min ",minimum(cells))
 end
end
go()
