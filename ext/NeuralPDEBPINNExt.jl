module NeuralPDEBPINNExt

using NeuralPDE
using NeuralPDE: NeuralPDE, AbstractTrainingStrategy, GridTraining, StochasticTraining,
    QuadratureTraining, WeightedIntervalTraining, BNNODE, BPINNstats,
    BPINNsolution, BayesianPINN, vector_to_parameters,
    safe_get_device, safe_expand, unique_networks, pinn_metadata,
    check_no_integrator_callback, expand_array_calls

using AdvancedHMC: AdvancedHMC, DiagEuclideanMetric, EndPointTS,
    FixedIntegrationTime, FixedNSteps, GeneralisedNoUTurn, HMC, HMCDA,
    HMCKernel, HMCSampler, Hamiltonian, JitteredLeapfrog, Leapfrog,
    MassMatrixAdaptor, MultinomialTS, NUTS, StanHMCAdaptor, StepSizeAdaptor,
    TemperedLeapfrog, Trajectory, find_good_stepsize
using ADTypes: AutoForwardDiff
using ComponentArrays: ComponentArrays, ComponentArray, getdata
using ConcreteStructs: @concrete
using Distributions: Distributions, Distribution, MvNormal, logpdf
using DomainSets: DomainSets
using ForwardDiff: ForwardDiff
using LinearAlgebra: Diagonal
using LogDensityProblems: LogDensityProblems
using Lux: Lux, StatefulLuxLayer, FromFluxAdaptor
using LuxCore: LuxCore, AbstractLuxLayer
using MCMCChains: MCMCChains, Chains, sample
using MonteCarloMeasurements: Particles
using Printf: @printf
using Random: Random
using Statistics: quantile
using Integrals: IntegralProblem, QuadGKJL
using SciMLBase: SciMLBase, isinplace, solve, remake
using SymbolicIndexingInterface: observed, parameter_values, state_values,
    symbolic_container
using SymbolicUtils: SymbolicUtils, unwrap, iscall, operation, arguments
using Symbolics: Symbolics, Differential
using ModelingToolkitBase: get_bcs, get_dvs, get_eqs, get_ivs, get_domain,
    getdefault, initial_conditions
using Optimisers: Adam
using OptimizationOptimisers: OptimizationOptimisers
using ModelingToolkit: ModelingToolkit

include("bpinn/advancedHMC_MCMC.jl")
include("bpinn/BPINN_ode.jl")
include("bpinn/PDE_BPINN.jl")

end # module
