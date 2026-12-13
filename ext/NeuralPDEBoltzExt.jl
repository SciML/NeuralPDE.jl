module NeuralPDEBoltzExt

using Boltz.Layers: PeriodicEmbedding
using NeuralPDE: NeuralPDE

NeuralPDE._fixed_state_vector_storage(::PeriodicEmbedding, name::Symbol) = name === :k

end
