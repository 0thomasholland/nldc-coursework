# Q6: stored ensembles + regenerated fc truths vs grid & det range
include("common.jl"); s=D("sde_ensembles"); d=D("deterministic"); b=D("bayes_det"); x=d["x"]
n=[b["x$(i)_nodes"] for i in 1:3]; dr=[extrema(x[i,:]) for i in 1:3]
for (k,E) in enumerate([s["ensemble_x1"];s["ensemble_x1_x23"]]); mx=vec(maximum(E,dims=1)); mx160=vec(maximum(E[1:1601,:],dims=1)); mn=vec(minimum(E,dims=1))
 bigt=[findfirst(>(n[1][end]),E[:,j]) for j in 1:200]; ft=[(i-1)/10 for i in bigt if i!==nothing]
 println(k<=3 ? "x1 " : "x23"," σ=",s["σ_vals"][mod1(k,3)],": members x1>grid top(3.58) in 400tu ",count(>(n[1][end]),mx)/200," in 160tu ",count(>(n[1][end]),mx160)/200," x1>det max ",count(>(dr[1][2]),mx)/200," x1<grid bottom ",count(<(n[1][1]),mn)/200, " median first exit lead ",isempty(ft) ? NaN : median(ft)," min ",isempty(ft) ? NaN : minimum(ft)); end
for k in ("sde","sde_x23"); f=load("fc_truth_$k.jld2"); X=f["x"]; t=f["t"]; e=D("event_forecast"); T0=e["t_obs_all"][end]; T1=e["future_event_times"][end]+5
 out(i,w)=count(v->v<n[i][1]||v>n[i][end],X[i,w])
 for (l,w) in (("assim",t.<=T0),("fc",(t.>T0).&(t.<=T1))); anyo=[any(X[i,j]<n[i][1]||X[i,j]>n[i][end] for i in 1:3) for j in axes(X,2)]
  anyd=[any(X[i,j]<dr[i][1]||X[i,j]>dr[i][2] for i in 1:3) for j in axes(X,2)]
  println(k," ",l," ranges ",[round.(extrema(X[i,w]),digits=2) for i in 1:3]," frac time off grid ",round(mean(anyo[w]),digits=3)," off det bbox ",round(mean(anyd[w]),digits=3)," first off grid t=",(q=findfirst(anyo.&w);q===nothing ? "-" : t[q])," std x1 ",std(X[1,w])); end
 up=t[2:end][(X[1,1:end-1].<2).&(X[1,2:end].>=2)]; println("  events ",round.(up,digits=1)); println("  T0=",T0," skill h",e[k*"_T_skill_horizon"]); obs=e["t_obs_all"]; Xo=reduce(hcat,[X[:,nearest_idx(t,q)] for q in obs]); println("  obs with truth off grid ",count(j->any(Xo[i,j]<n[i][1]||Xo[i,j]>n[i][end] for i in 1:3),axes(Xo,2))," of ",length(obs)) end
println("  det events ",D("event_forecast")["event_times"],D("event_forecast")["future_event_times"])
