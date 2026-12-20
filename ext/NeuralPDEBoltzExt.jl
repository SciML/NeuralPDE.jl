module NeuralPDEBoltzExt

using Boltz.Layers: PeriodicEmbedding
using NeuralPDE: NeuralPDE

function NeuralPDE._fixed_state_vector(
        ::PeriodicEmbedding, ::Type{T}, ::Val{:k}, x::Vector{<:AbstractFloat}
    ) where {T}
    return NeuralPDE.FixedStateVector{length(x), T}(Tuple(T.(x)))
end

end
