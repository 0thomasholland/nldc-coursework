include("lib.jl")
x=load(D*"deterministic.jld2")["x"]; p=make_params(); n=24; L=zeros(n);SB=zeros(n)
Threads.@threads for i in 1:n; r=lam1(p,x[:,1+20000*(i-1)].*(1+1e-3*i/n),50000.0;tol=1e-10); L[i]=r[2]==:ok ? mean(r[1])/2 : NaN; SB[i]=bse(r[1],2.0);end
println("λ1 by IC ",round.(L,digits=6)); ok=filter(isfinite,L); println("mean ",mean(ok)," sd ",std(ok)," n ",length(ok)," sem ",std(ok)/sqrt(length(ok))," mean block se ",mean(SB)," tau ",1/mean(ok)," range tau ",1 ./extrema(ok))
@time l,h=lyapunov_spectrum(p;tspan=(0.0,50000.0),u0=[0.05,0.,0.],abstol=1e-10,reltol=1e-10); println("repo function rerun λ=",l," DKY ",kaplan_yorke_dim(sort(l,rev=true)))
# jackknife on saved history
H=load(D*"deterministic.jld2")["λ_history"]; c=H.*(1:size(H,1)); inc=vcat(c[1:1,:],diff(c,dims=1))
for Lb in (800,1600); nb=size(inc,1)÷Lb; b=[mean(inc[(k-1)*Lb+1:k*Lb,i]) for k in 1:nb,i in 1:3]; tot=vec(sum(b,dims=1))
 ta=Float64[];dk=Float64[];s2=Float64[]; for k in 1:nb; m=(tot.-b[k,:])./(nb-1); push!(ta,1/m[1]);push!(dk,2+(m[1]+m[2])/abs(m[3]));push!(s2,2+m[1]/abs(m[3]));end
 jk(v)=sqrt((nb-1)/nb*sum(abs2,v.-mean(v))); println("jackknife L=$Lb tau SE ",jk(ta)," DKY SE ",jk(dk)," DKY(λ2=0) ",jk(s2)," λ2 mean/se ",mean(b[:,2])/(std(b[:,2])/sqrt(nb)));end
