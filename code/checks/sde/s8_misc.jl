include("common.jl"); d=D("deterministic"); x=d["x"]; td=d["t"]; s=D("sde_ensembles"); b=D("bayes_det"); n=[b["x$(i)_nodes"] for i in 1:3]; dr=[extrema(x[i,:]) for i in 1:3]
# periodicity at nu=1e-3
for ν in (0.0,1e-3); so=solve(ODEProblem(ode!,x[:,1],(0.,6000.),make_params(;ν)),Vern9();abstol=1e-10,reltol=1e-10,saveat=0.01); v=[u[1] for u in so.u]; pk=[v[k] for k in 300_000:length(v)-1 if v[k]>v[k-1]&&v[k]>=v[k+1]&&v[k]>0]; q=sort(unique(round.(pk,digits=3))); println("nu=$ν peaks>0 after 3000tu: n=",length(pk)," distinct(3dp)=",length(q)," ",length(q)<12 ? q : (q[1],q[end])); end
# decay/growth of small separation
for ν in (0.0,1e-3); f(u)=Array(solve(ODEProblem(ode!,u,(0.,2000.),make_params(;ν)),Vern9();abstol=1e-11,reltol=1e-11,saveat=1.0)); a=f(f(x[:,1])[:,end]); u=a[:,1]; c=f(u.+[1e-6,0,0]); a=f(u); e=[norm(a[:,i]-c[:,i]) for i in axes(a,2)]; println("nu=$ν sep from 1e-6, 80-tu max: ",[round(maximum(e[k:k+80]),sigdigits=2) for k in (1,400,800,1200,1600,1900)]); end
# lambda1 of dt=... skip; fig3c separations vs nu=1e-3 reference
ref=Array(solve(ODEProblem(ode!,s["u0_sde"],(400.,500.),make_params(;ν=1e-3)),Vern9();abstol=1e-10,reltol=1e-10,saveat=0.1)); r0=s["det_traj_3d"]
println("nu-only sep (fig3c ref nu=0): max ",round(maximum(norm(ref[:,i]-r0[:,i]) for i in 1:1001),digits=3)," @80 ",norm(ref[:,801]-r0[:,801]))
ex(t)=t<0 ? 0 : t
for T in s["trajs_3d"]; e=[norm(T[:,i]-ref[:,i]) for i in 1:1001]; e0=[norm(T[:,i]-r0[:,i]) for i in 1:1001]; pw(E,a,b)=round(sqrt(mean(E[a*10+1:b*10].^2)),digits=3); println("fig3c traj rms sep vs nu=1e-3 ref windows 0-30,30-40,40-70,70-80,80-100: ",[pw(e,a,b_) for (a,b_) in ((0,30),(30,40),(40,70),(70,80),(80,100))]," vs nu=0 ref: ",[pw(e0,a,b_) for (a,b_) in ((0,30),(30,40),(40,70),(70,80),(80,100))]); end
println("attractor diameter-ish std norm ",norm(std(x,dims=2)))
# blow-up fractions: dt=0.1 at nu=1e-3, 100tu ; and nu=0 SDE dt=1e-3
bad(so)=any(u->any(!isfinite,u)||abs(u[1])>12,so.u)
for (l,g) in (("x1",sde_diffusion!),("x23",sde_diffusion_x23!)); c=0; for m in 1:200; so=solve(SDEProblem(ode!,g,s["u0_sde"],(400.,500.),make_params(;σ=.01,ν=1e-3)),EulerHeun();dt=0.1,saveat=0.1,verbose=false,rng=MersenneTwister(900+m)); c+=bad(so); end; println("dt=0.1 nu=1e-3 $l blow-up in 100tu: $c/200"); end
for (l,g) in (("x1",sde_diffusion!),("x23",sde_diffusion_x23!)); c=zeros(Int,40); Threads.@threads for m in 1:40; so=solve(SDEProblem(ode!,g,s["u0_sde"],(400.,560.),make_params(;σ=.01,ν=0.0)),EulerHeun();dt=1e-3,saveat=0.1,verbose=false,rng=MersenneTwister(900+m)); c[m]=bad(so); end; println("nu=0 dt=1e-3 $l blow-up in 160tu: $(sum(c))/40"); end
# stage-3-like realisations
u=D("bayes_sde")["x_sde_initial"]
for (l,g) in (("x1",sde_diffusion!),("x23 shared",sde_diffusion_x23!)); R=zeros(200,5); Threads.@threads for m in 1:200; so=solve(SDEProblem(ode!,g,u,(0.,160.),make_params(;σ=.01,ν=1e-3);noise_rate_prototype=zeros(3)),EulerHeun();dt=1e-3,saveat=0.4,verbose=false,rng=MersenneTwister(77_000+m)); A=Array(so); O=A[:,11:10:401]
  og(B)=count(j->any(B[i,j]<n[i][1]||B[i,j]>n[i][end] for i in 1:3),axes(B,2)); od(B)=count(j->any(B[i,j]<dr[i][1]||B[i,j]>dr[i][2] for i in 1:3),axes(B,2)); od23(B)=count(j->any(B[i,j]<dr[i][1]||B[i,j]>dr[i][2] for i in 2:3),axes(B,2)); R[m,:]=[og(O)>0,od(O)>0,od23(O)>0,og(A)>0,minimum(A[2,:])]; end
 println("stage3-like $l 200 reals: any obs off grid ",mean(R[:,1])," any obs off det bbox ",mean(R[:,2])," x2/x3 off ",mean(R[:,3])," any 0.4-sample off grid ",mean(R[:,4])," median min x2 ",median(R[:,5])); end
for f in ("bayes_sde","bayes_sde_x23"); q=D(f); X=q["x_sde_at_obs"]; j=[j for j in 1:40 if any(X[i,j]<dr[i][1]||X[i,j]>dr[i][2] for i in 1:3)]; println(f," obs outside det bbox ",[(q["t_obs_abs"][k],round.(X[:,k],digits=2),round(q["z_scores_sde"][k],digits=1)) for k in j]," dense x1 range ",extrema(q["x1_sde_dense"])," frac dense > grid top ",mean(q["x1_sde_dense"].>n[1][end])); end
# baseline kick 0
r=MersenneTwister(11); println("kick 0 nu=0 failures: ",count(i->string(solve(ODEProblem(ode!,x[:,i],(0.,200.),make_params()),Vern9();abstol=1e-8,reltol=1e-8,save_everystep=false,verbose=false,maxiters=10^5).retcode)!="Success",rand(r,1:490_000,200)),"/200")
u=x[:,300_000]+[0,0.03,0.03]; so=solve(ODEProblem(ode!,u,(0.,200.),make_params()),Vern9();abstol=1e-8,reltol=1e-8,verbose=false,maxiters=10^5); println("example nu=0 kicked: ",so.retcode," t_end ",so.t[end]," u_end ",so.u[end])
