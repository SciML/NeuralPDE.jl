module NeuralPDEBoltzExt

using Boltz.Layers: PeriodicEmbedding
using NeuralPDE: NeuralPDE

function NeuralPDE._prepare_fixed_state_field(
        ::PeriodicEmbedding, ::Type{T}, ::Val{:k}, x::Vector{<:AbstractFloat}, _
    ) where {T}
    return NeuralPDE.FixedStateVector{length(x), T}(Tuple(T.(x)))
end

end
