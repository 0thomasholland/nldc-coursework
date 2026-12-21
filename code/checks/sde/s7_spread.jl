include("common.jl"); const S=D("sde_ensembles"); const X0=D("deterministic")["x"]; const G=[D("bayes_det")["x$(i)_nodes"] for i in 1:3]; const sg=[0.978,0.525,0.313]
g2!(du,u,p,t)=(du[1]=0;du[2]=p.σ;du[3]=0;nothing); g3!(du,u,p,t)=(du[1]=0;du[2]=0;du[3]=p.σ;nothing); gm!(du,u,p,t)=(du[1]=0;du[2]=p.σ;du[3]=-p.σ;nothing)
function ens(g,σ,shared,u,N,T,seed)
 A=Array{Float64}(undef,3,round(Int,T*10)+1,N); p=make_params(;σ,ν=1e-3); kw=shared ? (;noise_rate_prototype=zeros(3)) : (;)
 Threads.@threads for m in 1:N; so=solve(SDEProblem(ode!,g,u,(0.,T),p;kw...),EulerHeun();dt=1e-3,saveat=0.1,save_noise=false,verbose=false,rng=MersenneTwister(seed+m)); A[:,:,m]=Array(so)[:,1:size(A,2)]; end; A end
function rep(l,A); sd=vec(std(A[1,:,:],dims=2)); N=size(A,3); L=size(A,2); i(t)=round(Int,t*10)+1
 e=[(k=findfirst(j->A[1,j,m]>=2&&A[1,j-1,m]<2,2:L);k===nothing ? NaN : k/10) for m in 1:N]; ok=filter(!isnan,e)
 n3=[round(sqrt(sum(var(A[c,i(t),:])/sg[c]^2 for c in 1:3)),sigdigits=2) for t in (1,5,10,20,40)]
 off=mean(any(A[1,:,m].>G[1][end]) for m in 1:N)
 println(l,"\n   sd x1 @1,5,10,20,30,40: ",[round(sd[i(t)],sigdigits=3) for t in (1,5,10,20,30,40)]," normalised 3D @1,5,10,20,40 ",n3,"\n   first x1>2 time: n=",length(ok)," mean ",round(mean(ok),digits=2)," std ",round(std(ok),digits=2)," IQR ",round(quantile(ok,.75)-quantile(ok,.25),digits=2),"  frac leaving grid top ",off, L>3000 ? "\n   mean sd full $(round(mean(sd),digits=3)) 80-tu windows $([round(mean(sd[a*10+1:(a+80)*10]),digits=3) for a in 0:80:320])" : " mean sd 0-100 $(round(mean(sd),digits=3))"); end
u=S["u0_sde"]
if ARGS[1]=="a"; rep("x2 only σ=.01",ens(g2!,.01,false,u,200,400.,1_000_000)); rep("x3 only σ=.01",ens(g3!,.01,false,u,200,400.,2_000_000))
elseif ARGS[1]=="b"; rep("x2,x3 SHARED σ=.01",ens(sde_diffusion_x23!,.01,true,u,200,400.,3_000_000)); rep("x2,x3 indep σ/√2",ens(sde_diffusion_x23!,.01/sqrt(2),false,u,200,400.,4_000_000))
elseif ARGS[1]=="c"; println("(stored-seed regen) "); rep("x1 σ=.01",ens(sde_diffusion!,.01,false,u,200,400.,20_000)); rep("x2,x3 indep σ=.01",ens(sde_diffusion_x23!,.01,false,u,200,400.,120_000)); rep("x2,x3 ANTI-shared σ=.01",ens(gm!,.01,true,u,200,400.,5_000_000))
else; # multiple ICs through one cycle
 for off in (160,320,480,640,800); v=X0[:,250_000+off]; println("IC idx+",off," ",round.(v,digits=2)); rep(" x1",ens(sde_diffusion!,.01,false,v,100,100.,6_000_000)); rep(" x23 indep",ens(sde_diffusion_x23!,.01,false,v,100,100.,7_000_000)); rep(" x23 shared",ens(sde_diffusion_x23!,.01,true,v,100,100.,8_000_000)); end; end
