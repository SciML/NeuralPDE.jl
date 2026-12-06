struct EltypeAdaptor{T} end

(l::EltypeAdaptor)(x) = fmap(Adapt.adapt(l), x)

function (l::EltypeAdaptor)(x::AbstractArray{T}) where {T}
    return (isbitstype(T) || T <: Number) ? Adapt.adapt(l, x) : map(l, x)
end

function Adapt.adapt_storage(::EltypeAdaptor{T}, x::AbstractArray{S}) where {T, S}
    target_eltype = T <: Real && S <: Complex ? Complex{T} : T
    S === target_eltype && return x
    isconcretetype(target_eltype) || return convert(AbstractArray{target_eltype}, x)
    return convert.(target_eltype, x)
end

function Adapt.adapt_storage(::EltypeAdaptor{T}, x::AbstractArray{Union{}}) where {T}
    return similar(x, T)
end
