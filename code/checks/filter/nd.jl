include("lib.jl")
g=grid(50); h=step.(g); n=50; dV=prod(h); rng=MersenneTwister(3)
Ms=Dict(dt=>fmap(g,dt) for dt in (.1,.4,4.0,10/3,10.0,1.0))
mv(p)=posterior_mean_var(p,g...)
prop(p,dt,k)=(q=similar(p); for _ in 1:k; r=push!t(q,p,Ms[dt]); p,q=q,p; p./=r*dV; end; p)
nodes=[SVector(g[1][i],g[2][j],g[3][k]) for i in 1:n,j in 1:n,k in 1:n]
flow(u,T)=solve(ODEProblem(ode_static,u,(0.,T),P0),Tsit5();abstol=1e-8,reltol=1e-8,save_everystep=false,save_start=false).u[end]
function sdeflow(u,T,kind,rng); X=sde_path(u,T,kind,rng;ν=0.,dt=2e-3); SVector{3}(X[:,end]); end
wv(U,w)=(m=sum(w.*U)/sum(w); sum(w.*[(u.-m).^2 for u in U])/sum(w))
println("== excess variance per unit time from interpolation, blob σ=2dx, at random attractor points; compared with SDE σ=.01 (=1e-4/tu at source)")
for (T,opts) in ((4.0,((4.0,1),(.4,10),(.1,40))),(10.0,((10.0,1),(10/3,3),(1.0,10))))
 ex=Dict(o=>SVector{3,Float64}[] for o in opts); sd=Dict(k=>SVector{3,Float64}[] for k in 1:3); base=SVector{3,Float64}[]
 for r in 1:40; c=SVector{3}(xdet[:,rand(rng,1:length(tdet)-1000)])
  p=[exp(-.5*sum(((x-c)./(2 .*h)).^2)) for x in nodes]; p[p.<1e-6].=0; p./=sum(p)*dV
  I=findall(vec(p).>0); U=vec(nodes)[I]; w=vec(p)[I]; V=similar(U); Threads.@threads for a in eachindex(U); V[a]=flow(U[a],T); end
  vr=wv(V,w); push!(base,vr)
  for o in opts; push!(ex[o],SVector{3}(mv(prop(p,o...))[2])-vr); end
  # sde excess: use common draw, pairwise deviation about the deterministic image => variance added
  cw=cumsum(w); K=1500; for kd in 1:3; D=Vector{SVector{3,Float64}}(undef,K); ids=[searchsortedfirst(cw,rand(rng)*cw[end]) for _ in 1:K]; sds=rand(rng,1:10^9,K); Threads.@threads for a in 1:K; D[a]=sdeflow(U[ids[a]],T,kd,MersenneTwister(sds[a]))-V[ids[a]]; end; push!(sd[kd],sum(d.^2 for d in D)/K); end
 end
 md(v)=[median(getindex.(v,d))/T for d in 1:3]; mn(v)=[mean(getindex.(v,d))/T for d in 1:3]
 println("T=$T no-interp var (median) ",md(base).*T)
 for o in opts; println("  interp dt=",round(o[1],digits=2)," x",o[2]," median rate ",round.(md(ex[o]),sigdigits=3)," eq σ ",round.(sqrt.(max.(md(ex[o]),0)),digits=4)); end
 for k in 1:3; println("  SDE kind $k median rate ",round.(md(sd[k]),sigdigits=3)," eq σ ",round.(sqrt.(md(sd[k])),digits=4)); end
end
println("sheet factor exp(-.0809 t): ",[(t,exp(-.0809t)) for t in (.4,4,10,40,160,475)]," cell ",h)
println("== flat prior likelihood on grid"); x1=g[1]; for off in 0:.1:.5; y=x1[25]+off*h[1]; l=[exp(-.5*((y-x)/.05)^2) for x in x1]; l./=sum(l); mu=sum(l.*x1); println("offset $off dx: mean err ",round(mu-y,digits=4)," std ",round(sqrt(sum(l.*(x1.-mu).^2)),digits=4)," nodes within 1σ ",count(abs.(x1.-y).<=.05)); end
let Z=Float64[]; for _ in 1:200000; xt=x1[25]+rand(rng)*h[1]; y=xt+.05randn(rng); l=[exp(-.5*((y-x)/.05)^2) for x in x1[18:33]]; l./=sum(l); xx=x1[18:33]; mu=sum(l.*xx); push!(Z,(xt-mu)/sqrt(sum(l.*(xx.-mu).^2))); end; println("flat prior exact-truth z on grid: std ",std(Z)," mean|z| ",mean(abs.(Z))," cover ",mean(abs.(Z).<=1)," max ",maximum(abs.(Z))); end
