using JLD2, Statistics, Printf
d=load(ENV["SUBMITTED_CODE"]*"/data/event_forecast.jld2"); τ=d["lyapunov_time"]; clim=d["σ_climate"]
det=load(ENV["SUBMITTED_CODE"]*"/data/deterministic.jld2"); X=det["x"]; mc=mean(X[1,:])
et=d["event_times"]; fe=d["future_event_times"]; to=d["t_obs_all"]
println("obs window ",to[1]," ",to[end]," len/τ ",(to[end]-to[1])/τ," nobs ",length(to)," events ",et[1]," ",et[end]," future ",fe)
cyc=median(diff(et)); println("cycle ",cyc," cycles in window ",diff(et))
rms(x)=sqrt(mean(abs2,x))
println("clim mean $mc std $clim ; mean x1 forecast end")
for c in ("ode","sde","sde_x23")
 t=d[c*"_t_forecast"].-to[end]; m=d[c*"_mean_x1_forecast"]; s=d[c*"_std_x1_forecast"]; x=d[c*"_x1_true_forecast"]
 z=abs.(m.-x)./max.(s,1e-6)
 sm(w)=[mean(z[max(1,i-w÷2):min(end,i+w÷2)]) for i in eachindex(z)]
 hz(w,th)=(k=findfirst(sm(w).>=th); k===nothing ? NaN : t[k])
 w0=round(Int,cyc/4)
 println("== $c w0=$w0")
 for w in (1,5,10,15,20,25,30,40); println("  w=$w ",[(th,hz(w,th)) for th in (1.3,1.4,1.5,1.6,1.7,2.0)]); end
 cz=cumsum(z)./(1:length(z)); 
 crossings(v,th)=[t[i] for i in 2:length(v) if (v[i]>=th)!=(v[i-1]>=th)]
 println("  zbar first>=1: ",(k=findfirst(cz.>=1); k===nothing ? nothing : (t[k],t[k]/τ)), " first>=.798: ",(k=findfirst(cz.>=sqrt(2/π)); k===nothing ? nothing : (t[k],t[k]/τ))," all .798 crossings ",crossings(cz,sqrt(2/π)), " 1: ",crossings(cz,1)," zbar(end) ",cz[end])
 cov=cumsum(z.<=1)./(1:length(z)); println("  coverage last>=68 ",t[findlast(cov.>=.68)]," first<68 ",t[findfirst(cov.<.68)]," crossings ",crossings(cov,.68)," cov at end ",cov[end])
 h=d[c*"_T_skill_horizon"]; k=findfirst(t.>=h)
 println("  at skill horizon $h: std ",s[k]," /clim ",s[k]/clim, " first std>0.5clim ",t[findfirst(s.>=.5clim)]," first >.9 ",(q=findfirst(s.>=.9clim); q===nothing ? nothing : t[q])," max std/clim ",maximum(s)/clim)
 x0=x[1]; println("  lead, RMSE model/clim/persist, meanstd, mean, true")
 for (a,b) in ((0,20),(20,40),(40,60),(60,80),(80,120),(120,160),(160,240),(240,475)); r=findall(a.<t.<=b); @printf("   %d-%d  %.3f %.3f %.3f  sd %.3f\n",a,b,rms((m.-x)[r]),rms((mc.-x)[r]),rms((x0.-x)[r]),mean(s[r])); end
 # cum RMSE skill vs climatology, peak timing
 r=[rms((m.-x)[max(1,i-10):min(end,i+10)])/rms((mc.-x)[max(1,i-10):min(end,i+10)]) for i in eachindex(x)]; println("  first windowed RMSE(21)>clim-mean RMSE: ",t[findfirst(r.>=1)])
 pk(v)=[(t[i],round(v[i],digits=2)) for i in 11:length(v)-10 if v[i]==maximum(v[i-10:i+10]) && v[i]>-0.2]
 println("  true peaks ",pk(x)); println("  mean peaks ",pk(m))
end
p=load(ENV["SUBMITTED_CODE"]*"/data/predictability.jld2"); println("entropy ",round.(p["entropy_vals"][1:3:174],digits=2)); println(p["H_climate"]," max ",maximum(p["entropy_vals"]))
i=load(ENV["SUBMITTED_CODE"]*"/data/interval_sensitivity.jld2"); println(i)
