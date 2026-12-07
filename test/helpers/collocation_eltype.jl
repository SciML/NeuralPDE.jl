using MLDataDevices: get_device
using NeuralPDE
using QuasiMonteCarlo: LatinHypercubeSample
using Random: Xoshiro
using Test

function test_collocation_adaptor(DeviceArray)
    adaptor = NeuralPDE.EltypeAdaptor{Float32}()
    coords = DeviceArray(Float64[0.25 0.75])
    expected_coords = Float32[0.25 0.75]

    @testset "Numeric arrays on $DeviceArray" begin
        for (input, expected) in (
                (coords, expected_coords),
                (DeviceArray(ComplexF64[0.25 + 0.75im]), ComplexF32[0.25 + 0.75im]),
                (DeviceArray(zeros(Float64, 1, 0)), zeros(Float32, 1, 0)),
            )
            output = adaptor(input)
            @test output isa DeviceArray{eltype(expected)}
            @test get_device(output) == get_device(input)
            @test Array(output) == expected
            @test adaptor(output) === output
        end
    end

    return @testset "Nested batches on $DeviceArray" begin
        converted = only(adaptor((; batches = [coords])).batches)
        @test converted isa DeviceArray{Float32}
        @test get_device(converted) == get_device(coords)
        @test Array(converted) == expected_coords
    end
end

function test_collocation_loss(DeviceArray)
    θ = DeviceArray(Float32[1])
    function residual(coords, θ)
        @test coords isa DeviceArray{Float32, 2}
        @test get_device(coords) == get_device(θ)
        return θ .* coords
    end

    @testset "Grid training on $DeviceArray" begin
        coords = DeviceArray(Float64[0.25 0.75])
        loss = get_loss_function(θ, residual, coords, Float32, GridTraining(0.5))
        @test loss(θ) === 5.0f0 / 16
    end

    return @testset "Quasi-random training on $DeviceArray with resampling = $resampling" for resampling in (true, false)
        strategy = QuasiRandomTraining(
            4; resampling, minibatch = 2, sampling_alg = LatinHypercubeSample(Xoshiro(17))
        )
        loss = get_loss_function(θ, residual, ([0.0], [1.0]), Float32, strategy)
        @test loss(θ) isa Float32
    end
end
