include("lib.jl")
qtl(p,g,x)=(n=length(g[1]); ix=ntuple(d->clamp(round(Int,(x[d]-g[d][1])/step(g[d]))+1,1,n),3); pt=p[ix...]; sum(v for v in p if v<pt;init=0.)/sum(p))
D3=Dict(c=>(d=load(R*"/data/"*f); (y=d[c=="ODE" ? "y_obs" : "y_obs_sde"],x=d[c=="ODE" ? "x_true_obs" : "x_sde_at_obs"])) for (c,f) in (("ODE","bayes_det.jld2"),("SDE1","bayes_sde.jld2"),("SDE23","bayes_sde_x23.jld2")))
e=load(R*"/data/event_forecast.jld2"); to=e["t_obs_all"]
function st3(n,c,B,F;mr=100.0)
 g=grid(n); y,x=D3[c]; p=Float64.(gaussian_prior(g...,[0.,0,0],1.5)); q=similar(p); H=Vector{Array{Float32,3}}(undef,401); PP=Vector{Array{Float32,3}}(undef,40)
 dV=grid_volume(g...); H[1]=Float32.(p); z=zeros(40);qf=zeros(40);z2=[zeros(40) for _ in 1:2];sdv=zeros(40)
 for m in 1:40; for s in 1:10; push!t(q,p,B); p,q=q,p; p./=sum(p)*dV; H[(m-1)*10+s+1]=Float32.(p); end
  PP[m]=H[10m+1]; bayes!(p,g[1],y[m],.05); p./=dV; H[10m+1]=Float32.(p); mu,sdv[m]=moments1(p,g[1]); z[m]=(x[1,m]-mu)/sdv[m]; qf[m]=qtl(p,g,x[:,m]); end
 # smoother
 ps=copy(p); pn=similar(p); zs=zeros(40);qs=zeros(40); mu,s=moments1(ps,g[1]); zs[40]=(x[1,40]-mu)/s; qs[40]=qf[40]
 for i in 400:-1:1; pp= i%10==0 ? PP[i÷10] : H[i+1]; pf=H[i]
  Threads.@threads for a in eachindex(pn); @inbounds begin o=Int(F.idx[a]); if o==0; pn[a]=0.; else vs=tri(ps,o,F.w[1,a],F.w[2,a],F.w[3,a],n); vp=tri(pp,o,F.w[1,a],F.w[2,a],F.w[3,a],n); pn[a]= vp>1e-12 ? pf[a]*min(vs/vp,mr) : 0.; end end; end
  pn./=sum(pn)*dV; ps,pn=pn,ps
  if i>1&&(i-1)%10==0; m=(i-1)÷10; mu,s=moments1(ps,g[1]); zs[m]=(x[1,m]-mu)/s; qs[m]=qtl(ps,g,x[:,m]); end; end
 (zf=std(z),zs=std(zs),mz=mean(abs.(z)),qf=mean(qf),qs=mean(qs),sd=mean(sdv))
end
function st4(n,c,Ms,ld)
 g=grid(n); y=load(OUT*"/post_$c.jld2","y"); p=Float64.(gaussian_prior(g...,[0.,0,0],1.5)); q=similar(p); mm=1.0; mi=0
 for m in eachindex(to); for _ in 1:(m==1 ? 1 : 3); s=push!t(q,p,m==1 ? Ms[1] : Ms[2]); r=s/sum(p); r<mm&&(mm=r;mi=m); p,q=q,p; p./=s; end; bayes!(p,g[1],y[m],.05); end
 mu=zeros(475);sd=zeros(475); for k in 1:475; s=push!t(q,p,k==475 ? Ms[4] : Ms[3]); p,q=q,p; p./=s; mu[k],sd[k]=moments1(p,g[1]); end
 (horizons(mu,sd,e[c*"_x1_true_forecast"])...,minmass=mm,atobs=mi,sd20=sd[20],sd80=sd[80],sd160=sd[160],sd475=sd[475])
end
f(x)=x isa Integer ? x : round(x,sigdigits=4)
for n in parse.(Int,split(ARGS[1],",")); g=grid(n); 
 if ARGS[2]!="4"; B=fmap(g,.4); F=fmap(g,.4;fwd=true); for c in ("ODE","SDE1","SDE23"); println("S3 n=$n $c ",map(f,st3(n,c,B,F))); flush(stdout); end; end
 if ARGS[2]!="3"; ld=e["future_event_times"][end]+5-to[end]-474; Ms=[fmap(g,2.0),fmap(g,10/3),fmap(g,1.0),fmap(g,ld)]; for c in ("ode","sde","sde_x23"); println("S4 n=$n $c ",map(f,st4(n,c,Ms,ld))); flush(stdout); end; end
end
