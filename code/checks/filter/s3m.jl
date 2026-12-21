# stage 3 repeated over noise realisations (same start and random starts): z-std, q; filter only + smoother
include("lib.jl")
const g=grid(50); const B=fmap(g,.4); const F=fmap(g,.4;fwd=true); const pri=gaussian_prior(g...,[0.,0,0],1.5)
const I00=nearest_idx(tdet,419.4)
q3(p,x)=(ix=ntuple(d->clamp(round(Int,(x[d]-g[d][1])/step(g[d]))+1,1,50),3); pt=p[ix...]; s=0.;for v in p; v<pt&&(s+=v);end; s/sum(p))
function one(i0,c,seed)
 rng=MersenneTwister(seed); X= c==0 ? xdet[:,i0:i0+1600] : sde_path(xdet[:,i0],160.,c,rng); p=pri./sum(pri); q=similar(p); H=[Float32.(p)]; PP=Array{Float32,3}[]; z=zeros(40);qf=zeros(40);zs=zeros(40);qs=zeros(40)
 e2f=zeros(3);e2s=zeros(3)
 mm(p)=(n=50; m=zeros(3); @inbounds for k in 1:n,j in 1:n,i in 1:n; v=p[i,j,k]; m[1]+=v*g[1][i];m[2]+=v*g[2][j];m[3]+=v*g[3][k]; end; m./sum(p))
 for m in 1:40; for s in 1:10; r=push!s(q,p,B); p,q=q,p; r>0||return nothing; p./=r; push!(H,Float32.(p)); end
  push!(PP,H[end]); x=X[:,40m+1]; bayes!(p,g[1],x[1]+.05randn(rng),.05); isfinite(sum(p))||return nothing; H[end]=Float32.(p); a,b=moments1(p,g[1]); z[m]=(x[1]-a)/b; qf[m]=q3(p,x); m>5&&(e2f.+=(mm(p).-x).^2); end
 ps=copy(p);pn=similar(p); a,b=moments1(ps,g[1]); zs[40]=(X[1,end]-a)/b;qs[40]=qf[40]; e2s.+=(mm(ps).-X[:,end]).^2
 for i in 400:-1:1; pp= i%10==0 ? PP[i÷10] : H[i+1]; pf=H[i]; t=0.
  # NB real code uses density threshold 1e-12; here masses, so scale by dV
  @inbounds for a in eachindex(pn); o=Int(F.idx[a]); v=0.; if o!=0; vp=tri(pp,o,F.w[1,a],F.w[2,a],F.w[3,a],50); if vp>1e-12*2.9e-4; v=pf[a]*min(tri(ps,o,F.w[1,a],F.w[2,a],F.w[3,a],50)/vp,100.); end; end; pn[a]=v; t+=v; end
  t>0||return nothing; pn./=t; ps,pn=pn,ps
  if i>1&&(i-1)%10==0; m=(i-1)÷10; x=X[:,40m+1]; a,b=moments1(ps,g[1]); zs[m]=(x[1]-a)/b; qs[m]=q3(ps,x); m>5&&(e2s.+=(mm(ps).-x).^2); end; end
 (zf=std(z),zs=std(zs),qf=mean(qf),qs=mean(qs),rf=sqrt.(e2f./35),rs=sqrt.(e2s./35))
end
jobs=[(k,r,c) for k in 0:1 for r in 1:80 for c in 0:2]; rr=MersenneTwister(4); st=[rand(rr,300:480000) for _ in 1:80]; res=Vector{Any}(undef,length(jobs))
@time Threads.@threads :dynamic for a in eachindex(jobs); (k,r,c)=jobs[a]; res[a]=one(k==0 ? I00 : st[r],c,10r+c+k*10000); end
for k in 0:1, c in 0:2; G=[res[a] for a in eachindex(jobs) if jobs[a][1]==k&&jobs[a][3]==c]; ok=filter(!isnothing,G); Q(f)=round.(quantile((v->isnan(v) ? 1e9 : v).(f.(ok)),[.05,.25,.5,.75,.95]),digits=2)
 println(k==0 ? "report IC " : "random IC ",["ODE","SDE1","SDE23"][c+1]," n ",length(ok)," failed ",length(G)-length(ok)," zstd filter ",Q(x->x.zf)," smooth ",Q(x->x.zs)," q filter ",Q(x->x.qf)," smooth ",Q(x->x.qs)); println("    P(filter zstd>2) ",mean(!(x.zf<=2) for x in ok)," P(any nonfinite) ",mean(!isfinite(x.zf+x.zs) for x in ok)); println("    P(smoother RMSE<filter) x1,x2,x3 ",[round(mean(x.rs[d]<x.rf[d] for x in ok),digits=2) for d in 1:3]," P(qs>qf) ",round(mean(x.qs>x.qf for x in ok),digits=2)," median RMSE f ",[round(median(x.rf[d] for x in ok),digits=3) for d in 1:3]," s ",[round(median(x.rs[d] for x in ok),digits=3) for d in 1:3]); end
