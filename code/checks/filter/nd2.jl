include("lib.jl")
g=grid(50); h=collect(step.(g)); n=50; dV=prod(h); rng=MersenneTwister(3)
Ms=Dict(dt=>fmap(g,dt) for dt in (.4,1.0,10/3,2.0))
# (i) injected variance rate h^2 f(1-f)/dt at nodes adjacent to attractor (weighted by visit frequency)
cnt=zeros(n,n,n); for c in 1:3:size(xdet,2); ix=ntuple(d->round(Int,(xdet[d,c]-g[d][1])/h[d])+1,3); cnt[ix...]+=1; end
I=findall(vec(cnt).>0); W=vec(cnt)[I]; println("attractor cells at 50^3: ",length(I)," of 125000")
wq(v,w,q)=(o=sortperm(v);c=cumsum(w[o])/sum(w);v[o][searchsortedfirst(c,q)])
for dt in (.4,1.0,10/3); M=Ms[dt]; ok=[a for a in eachindex(I) if M.idx[I[a]]!=0]; J=I[ok]; w=W[ok]
 for d in 1:3; f=[Float64(M.w[d,q]) for q in J]; rate=h[d]^2 .*f.*(1 .-f)./dt
 println("dt=",round(dt,digits=2)," x$d injected var/tu: mean ",round(sum(rate.*w)/sum(w),sigdigits=3)," median ",round(wq(rate,w,.5),sigdigits=3)," => σ_eff(mean) ",round(sqrt(sum(rate.*w)/sum(w)),sigdigits=3)," ratio of var to 1e-4: ",round(sum(rate.*w)/sum(w)/1e-4,sigdigits=3)," P(rate>1e-4)=",round(sum(w[rate.>1e-4])/sum(w),digits=2)); end; end
# (iii) from filter posteriors: next-interval spread, grid vs particles vs SDE particles; also raw mass
nodes=vec([SVector(g[1][i],g[2][j],g[3][k]) for i in 1:n,j in 1:n,k in 1:n])
fl(u,T)=(s=solve(ODEProblem(ode_static,u,(0.,T),P0),Tsit5();abstol=1e-7,reltol=1e-7,save_everystep=false,save_start=false,verbose=false); s.retcode==ReturnCode.Success ? s.u[end] : SVector(NaN,NaN,NaN))
sd(V)=(ok=[v for v in V if all(isfinite,v)&&v[1]<g[1][end]]; (sqrt.(sum([(v.-sum(ok)/length(ok)).^2 for v in ok])/length(ok)),1-length(ok)/length(V)))
for (Δ,dts,k) in ((4.0,.4,10),(10.0,10/3,3))
 R1=[];Rg=[];Rs=Dict(1=>[],2=>[]);mass=[];cells=[];lost=[]
 for rep in 1:3; i0=rand(rng,1:400000); p=gaussian_prior(g...,[0.,0,0],1.5); q=similar(p)
  for m in 1:24; 
   if m>8; # current p is a posterior: particle reference
    N=1500; c=cumsum(vec(p)); ids=[searchsortedfirst(c,rand(rng)*c[end]) for _ in 1:N]; U=nodes[ids]
    V=[fl(u,Δ) for u in U]; s,l=sd(V); push!(R1,s); push!(lost,l)
    for kd in 1:2; Vs=[(X=sde_path(u,Δ,kd,rng;ν=0.,dt=5e-3); SVector{3}(X[:,end])) for u in U]; push!(Rs[kd],sd(Vs)[1]); end
    pp=sort(vec(p),rev=true); push!(cells,findfirst(cumsum(pp).>=.95*sum(pp)))
   end
   s0=1.; for _ in 1:k; r=push!t(q,p,Ms[dts])/sum(p); s0*=r; p,q=q,p; end; p./=sum(p)*dV
   if m>8; push!(Rg,sqrt.(posterior_mean_var(p,g...)[2])); push!(mass,s0); end
   xt=xdet[1,i0+round(Int,10Δ*m)]; bayes!(p,g[1],xt+.05randn(rng),.05); p./=dV
  end; end
 f(v)=round.([median(getindex.(v,d)) for d in 1:3],sigdigits=3); mv(v)=round.([sqrt(mean(getindex.(v,d).^2)) for d in 1:3],sigdigits=3)
 println("Δ=$Δ k=$k prior std after interval (median | rms): particles ",f(R1)," | ",mv(R1),"; grid ",f(Rg)," | ",mv(Rg),"; SDE1 ",f(Rs[1])," | ",mv(Rs[1]),"; SDE23 ",f(Rs[2])," | ",mv(Rs[2]))
 println("   raw mass ratio over interval: ",round.(quantile(Float64.(mass),[0,.1,.5,.9,1]),digits=3),"; particle fraction blowing up/leaving: ",round(mean(lost),digits=4),"; cells holding 95% of posterior: ",quantile(Float64.(cells),[0,.25,.5,.75,1]))
end
