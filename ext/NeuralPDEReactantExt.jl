module NeuralPDEReactantExt

using Enzyme: Enzyme, Const, Duplicated, Forward
using NeuralPDE: NeuralPDE, ODEPhi, cdev
using Reactant: @allowscalar, @trace

# Time derivative on the whole grid. autodiff = true: one forward JVP of the batched trial
# solution with an all-ones tangent; column i is u'(tᵢ) when column i of phi(ts) depends only on
# tᵢ (see the `autodiff` keyword of NNODE). autodiff = false: NNODE's forward difference.
function reactant_dudt(phi::ODEPhi, ts, θ, autodiff::Bool)
    if autodiff
        return only(
            Enzyme.autodiff(
                Forward, (φ, q, t) -> φ(cdev, t, q), Duplicated, Const(phi), Const(θ),
                Duplicated(ts, fill!(similar(ts), one(eltype(ts))))
            )
        )
    end
    ϵ = sqrt(max(eps(eltype(ts)), eps(real(eltype(θ)))))
    return (phi(cdev, ts .+ ϵ, θ) .- phi(cdev, ts, θ)) ./ ϵ
end

function NeuralPDE.reactant_loss(phi::ODEPhi, f, autodiff::Bool, ts, θ, p, batched::Bool)
    out = phi(cdev, ts, θ)
    du = reactant_dudt(phi, ts, θ, autodiff)
    # Same shape contract as the BatchedRHS inner_loss methods of NeuralPDE.
    if batched && phi.u0 isa Number
        fs = vec(f(vec(out), p, ts))
        dv = vec(du)
        length(fs) == length(dv) || throw(
            DimensionMismatch(
                "Batched scalar RHS returned $(length(fs)) values; expected $(length(dv))."
            )
        )
        return sum(abs2, fs .- dv) / length(ts)
    elseif batched
        fs = f(out, p, ts)
        size(fs) == size(du) || throw(
            DimensionMismatch("Batched RHS returned size $(size(fs)); expected $(size(du)).")
        )
        return sum(abs2, fs .- du) / length(ts)
    end
    # A traced loop keeps one copy of `f` in the compiled program instead of one per grid point.
    # The first term is outside the loop so `acc` has the eltype of `f` (wider for Float64 `p`, Float32 `u0`).
    if phi.u0 isa Number
        acc = @allowscalar abs2(f(out[1, 1], p, ts[1]) - du[1, 1])
        @trace for i in 2:length(ts)
            acc += @allowscalar abs2(f(out[1, i], p, ts[i]) - du[1, i])
        end
    else
        acc = @allowscalar sum(abs2, f(out[:, 1], p, ts[1]) .- du[:, 1])
        @trace for i in 2:length(ts)
            acc += @allowscalar sum(abs2, f(out[:, i], p, ts[i]) .- du[:, i])
        end
    end
    return acc / length(ts)
end

end
