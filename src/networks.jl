"""
    AdaptiveActivation(n, a, activation = identity; T = Float32)

Create a Lux layer that applies `activation` elementwise after scaling its input
by a trainable multiplier. The multiplier is initialized to `n * a` in type `T`,
and `n` must be finite and positive. Passing `a = inv(n)` initializes the multiplier
to exactly one in type `T`. For instance, `AdaptiveActivation(3, 1 / 3, tanh)` starts
with the same output as a plain `tanh` activation.

Place the layer after a linear `Lux.Dense` in a `Lux.Chain`. Each instance
has one multiplier shared by its input features and all samples in the batch.
"""
struct AdaptiveActivation{F, T <: AbstractFloat} <: AbstractLuxLayer
    activation::F
    initial_multiplier::T

    function AdaptiveActivation(
            n::Real, a::Real, activation::F = identity; T::Type{<:AbstractFloat} = Float32
        ) where {F}
        isfinite(n) && n > 0 || throw(ArgumentError("activation scale must be finite and positive"))
        multiplier = if isfinite(a) && a == inv(n)
            one(T)
        else
            working_type = promote_type(float(typeof(n)), float(typeof(a)), T)
            T(working_type(n) * working_type(a))
        end
        isfinite(multiplier) || throw(ArgumentError("initial activation multiplier must be finite"))
        return new{F, T}(activation, multiplier)
    end
end

function initialparameters(::AbstractRNG, layer::AdaptiveActivation)
    return (; multiplier = [layer.initial_multiplier])
end

parameterlength(::AdaptiveActivation) = 1

function (layer::AdaptiveActivation)(x::AbstractArray, ps, st::NamedTuple)
    return layer.activation.(ps.multiplier .* x), st
end
