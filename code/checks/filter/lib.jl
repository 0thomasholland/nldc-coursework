# cached backward/forward flow maps: numerically identical to predict_step!/smooth_step_rts! but the ODE solves are done once per (grid,dt)
include("common.jl")
const DET=load(R*"/data/deterministic.jld2"); const tdet=DET["t"]; const xdet=DET["x"]; const P0=make_params()
struct FMap; idx::Vector{Int32}; w::Matrix{Float32}; J::Vector{Float64}; n::Int; info::NamedTuple; end
grid(n)=make_grid(xdet';n_per_axis=n,margin=0.2)[1:3]
function fmap(g,dt;fwd=false)
  n=length(g[1]); N=n^3; idx=zeros(Int32,N); w=zeros(Float32,3,N); J=zeros(N); lj=zeros(N); bad=zeros(Bool,N); out=zeros(Bool,N)
  pr=ODEProblem(fwd ? aug_forward_static : aug_backward_static,SVector(0.,0.,0.,0.),(0.,dt),P0)
  lo=first.(g); h=step.(g); hi=last.(g)
  Threads.@threads for q in 1:N
    k=(q-1)÷(n*n)+1; r=(q-1)%(n*n); j=r÷n+1; i=r%n+1
    s=solve(remake(pr;u0=SVector(g[1][i],g[2][j],g[3][k],0.)),Vern9();abstol=1e-8,reltol=1e-8,save_everystep=false,verbose=false)
    u=s.u[end]; bad[q]=!(s.retcode==ReturnCode.Success); lj[q]=u[4]
    if !(lo[1]<=u[1]<=hi[1]&&lo[2]<=u[2]<=hi[2]&&lo[3]<=u[3]<=hi[3]); out[q]=true; continue; end
    a=ntuple(d->(u[d]-lo[d])/h[d],3); c=ntuple(d->min(floor(Int,a[d]),n-2),3)
    idx[q]=1+c[1]+n*c[2]+n*n*c[3]; for d in 1:3; w[d,q]=a[d]-c[d]; end
    J[q]=fwd ? 1.0 : exp(clamp(u[4],-30,30))
  end
  inb=.!out
  FMap(idx,w,J,n,(frac_out=mean(out),nbad=count(bad),bad_inb=count(bad.&inb),clamped=count((abs.(lj).>30).&inb),maxlogJ=any(inb) ? maximum(abs.(filter(isfinite,lj[inb]))) : NaN))
end
@inline function tri(p,o,w1,w2,w3,n)
  @inbounds begin
  a=p[o]*(1-w1)+p[o+1]*w1; b=p[o+n]*(1-w1)+p[o+n+1]*w1; c=p[o+n*n]*(1-w1)+p[o+n*n+1]*w1; d=p[o+n*n+n]*(1-w1)+p[o+n*n+n+1]*w1
  (a*(1-w2)+b*w2)*(1-w3)+(c*(1-w2)+d*w2)*w3 end
end
# returns raw mass before normalisation, relative to sum(p)=norm
function push!s(pn,p,m::FMap) # serial
  s=0.0
  @inbounds for q in eachindex(pn); o=m.idx[q]; if o==0; pn[q]=0; else v=tri(p,Int(o),m.w[1,q],m.w[2,q],m.w[3,q],m.n)*m.J[q]; pn[q]=v; s+=v; end; end
  s
end
function push!t(pn,p,m::FMap)
  Threads.@threads for q in eachindex(pn); @inbounds begin o=m.idx[q]; pn[q]= o==0 ? 0.0 : tri(p,Int(o),m.w[1,q],m.w[2,q],m.w[3,q],m.n)*m.J[q]; end; end
  sum(pn)
end
function moments1(p,x1); n=length(x1); s=0.;a=0.;b=0.; @inbounds for k in 1:n,j in 1:n; @simd for i in 1:n; v=p[i,j,k]; s+=v;a+=v*x1[i];b+=v*x1[i]^2;end;end; (a/s,sqrt(max(b/s-(a/s)^2,0))); end
function bayes!(p,g1,y,so); n=length(g1); l=[exp(-.5*((y-x)/so)^2) for x in g1]; s=0.; @inbounds for k in 1:n,j in 1:n,i in 1:n; p[i,j,k]*=l[i]; s+=p[i,j,k];end; p./=s; end
# additive-noise Euler-Heun; kind 0 ode-like(sigma 0),1 x1, 2 shared x23, 3 independent x23
function sde_path(u0,T,kind,rng;σ=.01,ν=1e-3,dt=5e-4,save=.1)
  p=make_params(ν=ν); u=SVector{3}(u0); ns=round(Int,save/dt); N=round(Int,T/save); X=zeros(3,N+1); X[:,1]=u; sq=σ*sqrt(dt)
  for a in 1:N; for _ in 1:ns
    dW= kind==0 ? SVector(0.,0.,0.) : kind==1 ? SVector(sq*randn(rng),0.,0.) : kind==2 ? (z=sq*randn(rng);SVector(0.,z,z)) : SVector(0.,sq*randn(rng),sq*randn(rng))
    f1=ode_static(u,p,0.); up=u+f1*dt+dW; u=u+.5dt*(f1+ode_static(up,p,0.))+dW
  end; X[:,a+1]=u; end; X
end
function horizons(m,s,x;nsm=20)
  z=abs.(m.-x)./max.(s,1e-6); n=length(z); sz=[mean(z[max(1,i-nsm÷2):min(n,i+nsm÷2)]) for i in 1:n]; f(k)=k===nothing ? n : k
  c=cumsum(z.<=1)./(1:n); cz=cumsum(z)./(1:n)
  (skill=f(findfirst(sz.>=1.5)),cov=something(findlast(c.>=.68),0),zb=f(findfirst(cz.>=1)))
end
