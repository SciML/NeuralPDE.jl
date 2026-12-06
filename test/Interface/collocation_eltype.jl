using JLArrays
include(joinpath(@__DIR__, "..", "helpers", "collocation_eltype.jl"))

JLArrays.allowscalar(false)
test_collocation_adaptor(JLArray)
