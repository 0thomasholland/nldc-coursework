include("common.jl")
# state + tangent vector, generic nu
function rhs6(u,p,t)
  x=SVector(u[1],u[2],u[3]); v=SVector(u[4],u[5],u[6])
  f=ode_static(x,p,t); w=jacobian_f(x,p)*v
  SVector(f[1],f[2],f[3],w[1],w[2],w[3])
end
const XB=40.0
blow(u,t,i)=u[1]>XB
const CB=DiscreteCallback(blow,terminate!,save_positions=(false,false))
# returns (λ1 per block increments, status, tend, last state); renorm each dt
function lam1(p,u0,T;Ttr=2000.0,dt=2.0,tol=1e-9)
  v=normalize(SVector(1.0,0.3,0.2)); u=SVector(u0[1],u0[2],u0[3],v[1],v[2],v[3])
  integ=init(ODEProblem(rhs6,u,(0.0,T),p),Vern9();abstol=tol,reltol=tol,save_everystep=false,maxiters=10^9,verbose=false)
  inc=Float64[]; t=0.0
  while t<T-1e-9
    t+=dt
    try; step!(integ,dt,true); catch; return inc,:err,integ.t,integ.u; end
    u=integ.u
    if !(all(isfinite,u)) || u[1]>XB || integ.t<t-1e-6; return inc,Symbol("blow_",integ.sol.retcode),integ.t,u; end
    n=norm(SVector(u[4],u[5],u[6])); t>Ttr && push!(inc,log(n))
    set_u!(integ,SVector(u[1],u[2],u[3],u[4]/n,u[5]/n,u[6]/n))
  end
  inc,:ok,integ.t,integ.u
end
function bse(inc,dt;L=800.0); m=round(Int,L/dt);nb=length(inc)÷m; nb<2&&return NaN; b=[mean(@view inc[(k-1)*m+1:k*m])/dt for k in 1:nb]; std(b)/sqrt(nb);end
