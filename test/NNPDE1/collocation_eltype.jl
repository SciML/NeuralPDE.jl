include(joinpath(@__DIR__, "..", "helpers", "collocation_eltype.jl"))

@testset "Float32 collocation" begin
    test_collocation_loss(Array)
    test_collocation_adaptor(Array)
    @test NeuralPDE.EltypeAdaptor{Float32}()(Union{}[]) isa Vector{Float32}
    @test NeuralPDE.EltypeAdaptor{AbstractFloat}()(Float64[0.25]) isa Vector{AbstractFloat}
end
