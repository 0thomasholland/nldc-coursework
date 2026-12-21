include("lib.jl")
x=load(D*"deterministic.jld2")["x"]; p=make_params()
f()=lyapunov_spectrum(p;tspan=(0.0,50000.0),u0=[0.05,0.,0.],abstol=1e-10,reltol=1e-10)[1]
a=f();b=f();BLAS.set_num_threads(1);c=f(); println("rerun ",a," ",a==b," 1 BLAS thread same: ",a==c," ",c)
g=[lyapunov_spectrum(p;tspan=(0.0,5000.0),u0=[0.05,0.,0.],abstol=1e-10,reltol=1e-10)[2]][1]; H=load(D*"deterministic.jld2")["λ_history"]
for n in (1,100,1000,2000,3000,4000,4600); println("history step $n saved ",H[n,1]," rerun ",g[n,1]);end
xc=x[1,:].-mean(x[1,:]); v=dot(xc,xc); ac(l)=dot(@view(xc[1:end-l]),@view(xc[l+1:end]))/v*(length(xc)/(length(xc)-l))
for n in (1,2,5,10,20,50,100,200,300); c0=round(Int,n*803.88); L=max(1,c0-150):min(c0+150,495000); println("max ACF near cycle $n (lag ",n*80.39," t.u.) ",maximum(ac(l) for l in L));end
