module NeuralPDEBoltzExt

using Boltz.Layers: PeriodicEmbedding
using Functors: fmap
using NeuralPDE: NeuralPDE

function NeuralPDE._prepare_fixed_state_field(::PeriodicEmbedding, T, ::Val{:idxs}, x, _)
    return fmap(x) do value
        value isa Vector{<:Integer} || return value
        return NeuralPDE.FixedStateVector{length(value), eltype(value)}(Tuple(value))
    end
end

function NeuralPDE._prepare_fixed_state_field(
        ::PeriodicEmbedding, ::Type{T}, ::Val{:k}, x::Vector{<:AbstractFloat}, _
    ) where {T}
    return NeuralPDE.FixedStateVector{length(x), T}(Tuple(T.(x)))
end

end
