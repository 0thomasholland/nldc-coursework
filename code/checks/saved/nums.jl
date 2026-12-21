# numbers the corrected text needs, from the saved files
using JLD2,Statistics,Printf
D=ENV["SUBMITTED_CODE"]*"/data/"
F=load(D*"event_forecast.jld2"); println(filter(k->occursin("horizon",k)||occursin("climate",k)||occursin("event_times",k),keys(F)))
r(z,n)=[mean(z[max(1,i-n÷2):min(end,i+n÷2)]) for i in eachindex(z)]
for c in ("ode","sde","sde_x23"); m,s,x,t=[F["$(c)_$k"] for k in ("mean_x1_forecast","std_x1_forecast","x1_true_forecast","t_forecast")]; t=t.-F["t_obs_all"][end]
 z=abs.(m.-x)./max.(s,1e-6); cz=cumsum(z)./(1:length(z)); cv=cumsum(z.<=1)./(1:length(z)); zs=r(z,20)
 f(p)=(i=findfirst(p);i===nothing ? NaN : t[i])
 println(c," skill1.5 ",f(zs.>=1.5)," 1.6 ",f(zs.>=1.6)," zbar.798 ",f(cz.>=sqrt(2/pi))," zbar1 ",f(cz.>=1)," cov first<.68 ",f(cv.<.68)," last>= ",t[findlast(cv.>=.68)]," mean end ",round(m[end],digits=3)," sd end ",round(s[end],digits=3)," rmse to end ",round(sqrt(mean((m.-x).^2)),digits=3)); end
for (f,x,m,sk) in (("bayes_det","x_true_obs","post_mean_hist","det"),("bayes_sde","x_sde_at_obs","post_mean_hist","sde"),("bayes_sde_x23","x_sde_at_obs","post_mean_hist","sde")); B=load(D*f*".jld2"); X=B[x]; M=hcat(B[m]...); 
 g(ms,n)=(h=n[2]-n[1]; [sum(n.*q)*h for q in ms[11:10:end]]); S=vcat([g(B[k],B[n])' for (k,n) in (("smoother_marginals","x1_nodes"),("smoother_marg_x2","x2_nodes"),("smoother_marg_x3","x3_nodes"))]...)
 println(f," filt rmse ",round.(sqrt.(mean((M.-X).^2,dims=2))[:],digits=3)," smooth ",round.(sqrt.(mean((S.-X).^2,dims=2))[:],digits=3)," q filt ",round(mean(B["skill_$sk"]),digits=3)," q sm ",round(mean(B["skill_smooth_$sk"]),digits=3)," z ",round(std(B["z_scores_$sk"]),digits=3)," zs ",round(std(B["z_scores_smooth_$sk"]),digits=3)); end
