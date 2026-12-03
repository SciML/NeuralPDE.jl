using NeuralPDE, Lux, Test
using ADTypes: AutoReactant
using Optimisers: Adam

@testset "NNODE adtype and autodiff defaults" begin
    chain = Chain(Dense(1 => 4, tanh), Dense(4 => 1))
    opt = Adam(0.01)

    alg = NNODE(chain, opt)
    @test alg.adtype === nothing
    @test alg.autodiff === false

    alg = NNODE(chain, opt; adtype = AutoReactant())
    @test alg.adtype isa AutoReactant
    @test alg.autodiff === true

    @test NNODE(chain, opt; adtype = AutoReactant(), autodiff = false).autodiff === false
    @test NNODE(chain, opt; adtype = AutoReactant(), autodiff = true).autodiff === true
    @test NNODE(chain, opt; autodiff = true).autodiff === true
    @test fieldtype(NNODE, :autodiff) === Bool
end
