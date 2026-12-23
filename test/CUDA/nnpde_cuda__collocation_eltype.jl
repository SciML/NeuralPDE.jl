using CUDA
include(joinpath(@__DIR__, "..", "helpers", "collocation_eltype.jl"))

CUDA.allowscalar(false)
test_collocation_adaptor(CuArray)
test_collocation_loss(CuArray)
