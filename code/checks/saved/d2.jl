using JLD2, Statistics
d=load(ENV["SUBMITTED_CODE"]*"/data/deterministic.jld2"); x=d["logε_tw"]; y=d["logC_tw"]; s=d["slope_region_tw"]
fit(I)=(a=x[I].-mean(x[I]);sum(a.*(y[I].-mean(y[I])))/sum(a.^2))
println("report window ",s," ε=",round.(10 .^x[[first(s),last(s)]],digits=3)," d2=",round(fit(s),digits=4))
for I in (2:7,5:13,7:15,9:18,14:22,20:25,27:33); println(I," ε=",round.(10 .^x[[first(I),last(I)]],sigdigits=3)," d2=",round(fit(I),digits=3)); end
