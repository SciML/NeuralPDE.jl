# Runs first in the group (file order): the clean subprocesses start before this process loads Reactant.
using NeuralPDE, Test

const FIXTURES = joinpath(@__DIR__, "..", "helpers", "nnode_reactant_fixtures.jl")
const REACTANT = Base.PkgId(Base.UUID("3c362404-f566-11ee-1572-e11a4b42c853"), "Reactant")

clean_julia(code) = readchomp(
    `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $code`
)

# Default NNODE (no adtype); its minimiser is compared across processes for T2a.
const DEFAULT_SOLVE = """
using Optimisers: Adam
sol = solve(
    ODEProblem(nr_fS, NR_u0S, NR_TSPAN, NR_pS),
    NNODE(nr_chain(1), Adam(0.01), nr_params(nr_chain(1), Float64); strategy = GridTraining(NR_DX));
    maxiters = 5, verbose = false
)
"""

@testset "T10a: NeuralPDE alone loads neither Reactant nor the extension" begin
    out = clean_julia(
        """
        include($(repr(FIXTURES)))
        reactant = Base.PkgId(Base.UUID($(repr(string(REACTANT.uuid)))), "Reactant")
        println(Base.get_extension(NeuralPDE, :NeuralPDEReactantExt) === nothing)
        println(haskey(Base.loaded_modules, reactant))
        $DEFAULT_SOLVE
        println(repr(collect(Float64, getdata(sol.original.u))))
        """
    )
    no_ext, reactant_loaded, θ_clean = split(out, '\n')[(end - 2):end]
    @test no_ext == "true"
    @test reactant_loaded == "false"
    global θ_DEFAULT_CLEAN = eval(Meta.parse(θ_clean))
end

@testset "T10b/c: extension loads with OptimizationReactant or Reactant" begin
    out = clean_julia(
        """
        using NeuralPDE, OptimizationReactant
        println(Base.get_extension(NeuralPDE, :NeuralPDEReactantExt) !== nothing)
        println(Base.get_extension(NeuralPDE, :NeuralPDEOptimizationReactantExt) !== nothing)
        """
    )
    @test split(out, '\n')[(end - 1):end] == ["true", "true"]
    out = clean_julia(
        """
        using NeuralPDE, Reactant
        println(Base.get_extension(NeuralPDE, :NeuralPDEReactantExt) !== nothing)
        """
    )
    @test last(split(out, '\n')) == "true"
end

using OptimizationReactant, Reactant
include(FIXTURES)

@testset "T10: no method ambiguities introduced by NeuralPDEReactantExt" begin
    ext = Base.get_extension(NeuralPDE, :NeuralPDEReactantExt)
    @test ext !== nothing
    amb = filter(a -> a[1].module === ext || a[2].module === ext, Test.detect_ambiguities(NeuralPDE, ext))
    @test isempty(amb)
end

@testset "T2a: loading OptimizationReactant does not change the default NNODE" begin
    sol = include_string(@__MODULE__, DEFAULT_SOLVE)
    @test collect(Float64, getdata(sol.original.u)) ≈ θ_DEFAULT_CLEAN rtol = 1.0e-12
end
