using JLD2
d = jldopen("code/data/event_forecast.jld2", "r")
println("t_assim_dense: ", length(d["ode_t_assim_dense"]))
println("t_obs_all: ", length(d["t_obs_all"]))
println("p_event_assimilation: ", length(d["ode_p_event_assim"]))
