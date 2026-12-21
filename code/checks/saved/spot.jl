using JLD2, Statistics, Printf
D=ENV["SUBMITTED_CODE"]*"/data/"; F=load(D*"event_forecast.jld2"); X=load(D*"deterministic.jld2")["x"]
r(x)=round.(x,digits=3)
for (f,k) in (("bayes_det","det"),("bayes_sde","sde"),("bayes_sde_x23","sde"))
 B=load(D*f*".jld2"); println(f," z-std filter ",r(std(B["z_scores_$k"]))," smoother ",r(std(B["z_scores_smooth_$k"])),"  mass filter ",r(mean(B["skill_$k"]))," smoother ",r(mean(B["skill_smooth_$k"])))
end
g=F["x1_nodes"]; println("grid x1 ",r(extrema(g))," dx ",r(g[2]-g[1])," dx2 ",r(diff(F["x2_nodes"])[1])," dx3 ",r(diff(F["x3_nodes"])[1])," det x1 range ",r(extrema(X[1,:]))," mean/sd ",r(mean(X[1,:]))," ",r(std(X[1,:])))
for c in ("ode","sde","sde_x23")
 tr=F[c*"_x1_true_assim"]; s=F[c*"_std_x1_assim"]; m=F[c*"_mean_x1_assim"]; tf=F[c*"_x1_true_forecast"]; mf=F[c*"_mean_x1_forecast"]; sf=F[c*"_std_x1_forecast"]
 z=abs.(m.-tr)./max.(s,1e-6)
 println(c," assim truth min ",r(minimum(tr))," collapsed sd<1e-6: ",count(<(1e-6),s)," |z|>3: ",r(mean(z.>3)),"; forecast sd at 50/83/100/200/400: ",r(sf[[50,83,100,200,400]])," mean@400 ",r(mf[400]))
 zf=abs.(mf.-tf)./sf; sm(n)=[mean(zf[max(1,i-n÷2):min(end,i+n÷2)]) for i in eachindex(zf)]
 println("   horizon n=20: ",findfirst(>=(1.5),sm(20)),"  n=6: ",findfirst(>=(1.5),sm(6)),"  RMSE lead1-100 fc ",r(sqrt(mean((mf[1:100].-tf[1:100]).^2)))," climatology ",r(sqrt(mean((mean(X[1,:]).-tf[1:100]).^2))))
end
