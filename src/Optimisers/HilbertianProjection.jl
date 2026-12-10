# Projection map
struct HilbertianProjectionMap{A}
  orthog  :: OrthogonalisationMap
  vel_ext :: AbstractVelocityExtension
  caches
  params
  function HilbertianProjectionMap(
    nC :: Int,
    orthog::OrthogonalisationMap,
    vel_ext::AbstractVelocityExtension;
    λ=0.5, α_min=0.1, α_max=1.0, α_min_decay_tol=0.0, step_split=:hilbertian, debug=false
  )
    θ  = allocate_in_domain(vel_ext.K)
    dC = [allocate_in_domain(vel_ext.K) for _ = 1:nC]
    θ_aux = allocate_in_domain(vel_ext.K)
    uhd = zero(vel_ext.U_reg)
    orth_caches = return_cache(orthog,dC,vel_ext.K)
    caches = (θ,θ_aux,dC,orth_caches,uhd)
    params = (;λ,α_min,α_max,α_min_decay_tol,step_split,debug)
    return new{typeof(vel_ext.K)}(orthog,vel_ext,caches,params)
  end
end

function update_descent_direction!(m::HilbertianProjectionMap,dV,C,dC,K,V_φ;max_displacement=nothing)
  θ, θ_aux, dC_aux, orthog_cache, uhd = m.caches
  U_reg = m.vel_ext.U_reg
  _interpolate_onto_rhs!(θ,U_reg,uhd,dV,V_φ) # Required because θ is a vector from allocate_in_domain(vel_ext.K)
  for i ∈ eachindex(dC)
    _interpolate_onto_rhs!(dC_aux[i],U_reg,uhd,dC[i],V_φ)
  end
  return _update_descent_direction!(m,θ,C,dC_aux,K,θ_aux,orthog_cache,max_displacement)
end

function _update_descent_direction!(m::HilbertianProjectionMap,θ,C,dC,K,θ_aux,orthog_cache,
    max_displacement=nothing)
  # Orthogonalisation of dC
  dC_orthog, normsq, nullity = evaluate!(orthog_cache,m.orthog,dC,K)

  # Project θ and normalize
  project_θ!(θ,dC_orthog,normsq,K,θ_aux)

  # Displacement step: split the largest boundary displacement of one evolution
  if m.params.step_split === :displacement
    debug_print(m.orthog,θ,dC,dC_orthog,K,θ_aux,nullity,3,m.params.debug)
    θ, max_c = displacement_step!(θ,C,dC_orthog,dC,normsq,K,θ_aux,m.params.λ,max_displacement)
    if m.params.debug && i_am_main(local_views(θ_aux))
      @printf("  Displacement step: λ*max|w|/s = %.3e%s\n",max_c,
        max_c >= 1 ? ", the whole step corrects the constraints" : "")
    end
    return θ
  end

  # Calculate αᵢ
  λ, α_min, α_max = m.params.λ, m.params.α_min, m.params.α_max
  α_min_decay_tol = m.params.α_min_decay_tol
  α, ∑α², debug_flag = compute_α(C,dC_orthog,dC,normsq,K,θ_aux,λ,α_min,α_max,α_min_decay_tol)

  # Print debug info (if requested)
  debug_print(m.orthog,θ,dC,dC_orthog,K,θ_aux,nullity,debug_flag,m.params.debug)

  # Calculate direction
  θ .*= sqrt(1-∑α²)
  for (i,n) in enumerate(normsq)
    if !iszero(n)
      θ .+= (α[i]/sqrt(n)) .* dC_orthog[i]
    end
  end
  return θ
end

# Form projection operator for Cperp: P_C⟂(θ) = θ - ∑[(̄vᵢ ⋅ m)/|̄vᵢ|² ̄vᵢ]
#  where ̄vᵢ spans C and ̄vᵢ ⋅ ̄vⱼ = δᵢⱼ. Returns P_C⟂(θ)/norm(P_C⟂(θ))
function project_θ!(θ,dC_orthog,normsq,K,θ_aux)
  mul!(θ_aux,K,θ)
  for (i,n) in enumerate(normsq)
    if !iszero(n)
      αi = dot(dC_orthog[i],θ_aux)
      θ .-= (αi/n) .* dC_orthog[i] # [(̄vᵢ ⋅ m)/|̄vᵢ|² ̄vᵢ]
    end
  end
  # Check if projected dV is zero vector
  mul!(θ_aux,K,θ)
  θ_norm = sqrt(dot(θ,θ_aux))
  if !iszero(θ_norm)
    θ ./= θ_norm
  end
end

# Compute α coefficents using αᵢ|̄vᵢ| = λCᵢ - ∑ⱼ₌₁ⁱ⁻¹[ αⱼ(̄vⱼ⋅vᵢ)/|̄vⱼ| ]
function compute_α(C,dC_orthog,dC,normsq,K,P,λ,α_min,α_max,α_min_decay_tol)
  α = copy(C)
  for i = 1:length(C)
    if iszero(normsq[i])
      α[i] = zero(eltype(α))
    else
      mul!(P,K,dC[i])
      for j = 1:i-1
        if !iszero(normsq[j])
          # Compute -∑ⱼ₌₁ⁱ⁻¹[ αⱼ(̄vⱼ⋅vᵢ)/|̄vⱼ| ]
          α[i] -= α[j]*dot(dC_orthog[j],P)/sqrt(normsq[j])
        end
      end
      α[i] /= sqrt(normsq[i]) # |̄vᵢ|
    end
  end

  # Scale α according to α_min/α_max with adaptive α_min decay
  ∑α² = λ^2*dot(α,α)
  debug_flag = 0
  _α_min = iszero(α_min_decay_tol) ? α_min :
    α_min * min(one(eltype(C)), maximum(abs,C) / α_min_decay_tol)
  if ∑α² > α_max
    λ *= sqrt(α_max/∑α²)
    ∑α² = α_max
    debug_flag = 1
  elseif _α_min > 0 && ∑α² < _α_min
    λ *= sqrt(_α_min/∑α²)
    ∑α² = _α_min
    debug_flag = 2
  end
  α .*= λ
  return α, ∑α², debug_flag
end

# Displacement step (step_split = :displacement). On entry, θ holds the projected
#  objective direction ĝ. The evolver moves the boundary by s*θ/max|θ|, where s is the
#  largest displacement of one evolution. The constraint part of θ is c = (λ/s)*w, where
#  the Gauss-Newton correction w = ∑ αᵢ ̄vᵢ/|̄vᵢ| satisfies (vᵢ⋅w) = Cᵢ (α with λ = 1 and
#  no bounds). With max|θ| = 1, c moves the boundary by λ*w, so to first order C changes
#  to (1-λ)*C. The objective part a*ĝ takes the rest of the step, with the smallest a
#  such that max|c + a*ĝ| = 1. If max|c| ≥ 1 or ĝ = 0, θ = c/max|c| and the boundary
#  moves by s. Returns θ and max|c| = λ*max|w|/s.
function displacement_step!(θ,C,dC_orthog,dC,normsq,K,P,λ,s)
  @assert s > 0 "The displacement step requires the largest boundary displacement s > 0"

  # Constraint part c = (λ/s)*w
  α, _, _ = compute_α(C,dC_orthog,dC,normsq,K,P,1.0,0.0,Inf,0.0)
  c = P
  fill!(c,zero(eltype(c)))
  for (i,n) in enumerate(normsq)
    if !iszero(n)
      c .+= (λ/s*α[i]/sqrt(n)) .* dC_orthog[i]
    end
  end
  max_c = maximum(abs,c)

  # Objective part: the smallest a with max|c + a*ĝ| = 1, infinite for ĝ = 0
  a = typemax(max_c)
  if max_c < 1
    ratio = similar(θ)
    ratio .= _displacement_ratio.(θ,c)
    a = minimum(ratio)
  end

  # Direction. A NaN in ĝ gives a = NaN and is passed on to θ.
  if !isinf(a)
    θ .= c .+ a .* θ
  elseif !iszero(max_c)
    θ .= c ./ max_c
  else
    fill!(θ,zero(eltype(θ)))
  end
  return θ, max_c
end

# Value of a at which |cₖ + a*ĝₖ| reaches 1, given |cₖ| < 1. Infinite for ĝₖ = 0.
_displacement_ratio(g,c) = iszero(g) ? typemax(g) : (1 - sign(g)*c)/abs(g)

# Enable optimisations when not using auto diff. Without autodiff, we can compute
#   sensitivities with a small cost and avoid recomputing the whole forward problem
#   after the line search. When using AD we solve an adjoint problem for each constraint
#   which is costly if done at each iteration of the line search.
struct WithAutoDiff end
struct NoAutoDiff end

"""
    struct HilbertianProjection <: Optimiser

A Hilbertian projection method as described by Wegert et al., 2023
([link](https://doi.org/10.1007/s00158-023-03663-0)).

# Parameters

- `problem::AbstractPDEConstrainedFunctionals{N}`: The objective and constraint setup.
- `ls_evolver::AbstractLevelSetEvolution`: Solver for the evolution and reinitisation equations.
- `vel_ext::AbstractVelocityExtension`: The velocity-extension method for extending
  shape sensitivities onto the computational domain.
- `projector::HilbertianProjectionMap`: Sensitivity information projector
- `history::OptimiserHistory{Float64}`: Historical information for optimisation problem.
- `converged::Function`: A function to check optimiser convergence.
- `has_oscillations::Function`: A function to check for oscillations.
- `params::NamedTuple`: Optimisation parameters.
"""
struct HilbertianProjection{A} <: Optimiser
  problem           :: AbstractPDEConstrainedFunctionals
  ls_evolver        :: AbstractLevelSetEvolution
  vel_ext           :: AbstractVelocityExtension
  projector         :: HilbertianProjectionMap
  history           :: OptimiserHistory
  converged         :: Function
  has_oscillations  :: Function
  params            :: NamedTuple
  φ0 # TODO: Remove me please

  @doc """
      HilbertianProjection(
        problem    :: AbstractPDEConstrainedFunctionals{N},
        ls_evolver :: AbstractLevelSetEvolution,
        vel_ext    :: AbstractVelocityExtension,
        φ0;
        orthog = HPModifiedGramSchmidt(),
        λ=0.5, α_min=0.1, α_max=1.0, α_min_decay_tol=0.0, step_split=:hilbertian,
        γ=0.1, reinit_mod = 1,
        ls_enabled = true, ls_max_iters = 10, ls_δ_inc = 1.1, ls_δ_dec = 0.7,
        ls_ξ = 1, ls_ξ_reduce_coef = 0.0025, ls_ξ_reduce_abs_tol = 0.01,
        ls_γ_min = 0.001, ls_γ_max = 0.1,
        maxiter = 1000, verbose=false, constraint_names = map(i -> Symbol("C_\$i"),1:N),
        converged::Function = default_hp_converged, debug = false,
        has_oscillations::Function = (ls_enabled ? (args...)->false : default_has_oscillations),
        os_γ_mult = 0.5
    ) where N

  Create an instance of `HilbertianProjection` with several adjustable defaults
  including the orthogonalisation method. By default the later is [`HPModifiedGramSchmidt`](@ref).

  # Required

  - `problem::AbstractPDEConstrainedFunctionals{N}`: The objective and constraint setup.
  - `ls_evolver::AbstractLevelSetEvolution`: Solver for the evolution and reinitisation equations.
  - `vel_ext::AbstractVelocityExtension`: The velocity-extension method for extending
    shape sensitivities onto the computational domain.
  - `φ0`: An initial level-set function defined as a FEFunction or GridapDistributed equivilent.

  # Algorithm defaults

  - `γ = 0.1`: Initial coeffient on the time step size for solving the Hamilton-Jacobi evolution equation.
  - `maxiter = 1000`: Maximum number of algorithm iterations.
  - `verbose=false`: Verbosity flag.
  - `constraint_names = map(i -> Symbol("C_\$i"),1:N)`: Constraint names for history output.
  - `converged::Function = default_hp_converged`: Convergence criteria.
  - `has_oscillations::Function = (ls_enabled ? (args...)->false : default_has_oscillations`:
    By default this is disabled when a line search in enabled.
  - `os_γ_mult = 0.5`: Decrease multiplier for `γ` when `has_oscillations` returns true
  - `debug = false`: Debug flag.
  - `α_min ∈ [0,1] = 0.1`: Controls lower bound on on the projected objective descent coefficent.
    `α_min = 1` ignores the objective function and instead solves a constraint satisfaction problem.
  - `α_max ∈ [0,1] = 1.0`: Controls the upper bound on the projected objective descent coeffient.
    Typically this shouldn't change unless wanting to approach the optimum 'slower'.
  - `α_min_decay_tol = 0.0`: Tolerance for adaptive `α_min` decay. When non-zero,
    the effective lower bound is scaled by `min(1, max|C| / α_min_decay_tol)`,
    which lets `α_min` smoothly decay to zero as constraints approach saturation
    (`|C| → 0`). This prevents oscillation around the feasible set near
    convergence. The default of `0.0` disables decay (original behavior).
    A reasonable choice is roughly an order of magnitude above the constraint
    convergence tolerance `C_tol` (e.g. `α_min_decay_tol = 0.01` with `C_tol = 0.001`).
  - `λ = 0.5`: The rate of constraint decrease. With `step_split = :displacement`,
    the fraction of C that one iteration corrects to first order. A step that the
    line search reduces corrects a smaller fraction.
  - `step_split = :hilbertian`: Split of the step between the objective and the
    constraints. `:hilbertian` bounds the constraint part ∑α² by `α_min` and `α_max`.
    ∑α² depends on the length unit of the mesh, so the result can depend on this unit.
    `:displacement` splits the largest boundary displacement of one evolution,
    `get_max_displacement(ls_evolver,γ)`. The constraint part is λ times the
    Gauss-Newton correction, the smallest displacement in the norm of the velocity
    extension that removes C to first order. To first order, the constraints therefore
    change from C to (1-λ)C (Feppon et al., 2020, [link](https://doi.org/10.1051/cocv/2020015)).
    The objective part takes the rest of the displacement. It is zero if the
    constraint part needs all of it. This split does not depend on the length unit
    and does not use `α_min`, `α_max` and `α_min_decay_tol`.

  Note that in practice we usually only adjust `α_min` to control the balance between improving the
  objective or constraints.

  # Line search defaults

  - `ls_enabled = true`: Set whether a line search is used.
  - `ls_max_iters = 10`: Maximum number of line search iterations.
  - `ls_δ_inc = 1.1`: Increase multiplier for `γ` on acceptance.
  - `ls_δ_dec = 0.7`: Decrease multiplier for `γ` on rejection.
  - `ls_ξ = 1.0`: Line search tolerance for objective reduction.
  - `ls_ξ_reduce_coef = 0.0025`: Coeffient on `ls_ξ` if constraints within tolerance (see below).
  - `ls_ξ_reduce_abs_tol = 0.01`: Tolerance on constraints to reduce `ls_ξ` via `ls_ξ_reduce_coef`.
  - `ls_γ_min = 0.001`: Minimum coeffient on the time step size for solving the HJ evolution equation.
  - `ls_γ_max = 0.1`: Maximum coeffient on the time step size for solving the HJ evolution equation.
  - `ls_enable_it = 1`: Enable line search after this many iterations.

  A more concervative evolution of the boundary can be achieved by decreasing `ls_γ_max`.

  !!! note
      The line search has been adjusted so that it is only enforced once the constraints
      are within a set tolerance. This generally leads to better optimisation histories, especially
      for problems where constraints are far from saturation and the objective must decrease to
      improve the constraints.

      This can be set to always be enfored by taking `ls_ξ = 0.0025` and `ls_ξ_reduce_coef = 0.1`.
  """
    function HilbertianProjection(
    problem    :: AbstractPDEConstrainedFunctionals{N},
    ls_evolver :: AbstractLevelSetEvolution,
    vel_ext    :: AbstractVelocityExtension,
    φ0;
    orthog = HPModifiedGramSchmidt(),
    λ=0.5, α_min=0.1, α_max=1.0, α_min_decay_tol=0.0, step_split=:hilbertian,
    γ=0.1, reinit_mod = 1,
    ls_enabled = true, ls_max_iters = 10, ls_δ_inc = 1.1, ls_δ_dec = 0.7,
    ls_ξ = 1, ls_ξ_reduce_coef = 0.0025, ls_ξ_reduce_abs_tol = 0.01,
    ls_γ_min = 0.001, ls_γ_max = 0.1, ls_enable_it = 1,
    maxiter = 1000, verbose=false, constraint_names = map(i -> Symbol("C_$i"),1:N),
    converged::Function = default_hp_converged, debug = false,
    has_oscillations::Function = (ls_enabled ? (args...)->false : default_has_oscillations),
    os_γ_mult = 0.5,
    γ_reinit=NaN
  ) where N

    @assert isnan(γ_reinit) "γ_reinit has been removed from all optimisers. Please set this
      in the corresponding reinitialiser (i.e., FiniteDifferenceReinitialiser)"
    @assert α_min <= α_max "We require α_min <= α_max"
    @assert step_split ∈ (:hilbertian,:displacement) "step_split must be :hilbertian or :displacement"
    @assert step_split === :hilbertian || 0 < λ <= 1 "The displacement step requires 0 < λ <= 1"

    constraint_names = map(Symbol,constraint_names)
    al_keys = [:J,constraint_names...,:γ]
    al_bundles = Dict(:C => constraint_names)
    T = eltype(get_vector_type(get_ls_space(ls_evolver)))
    history = OptimiserHistory(T,al_keys,al_bundles,maxiter,verbose)
    projector = HilbertianProjectionMap(N,orthog,vel_ext;λ,α_min,α_max,α_min_decay_tol,step_split,debug)

    # Optimisation when not using AD
    A = ((typeof(problem.analytic_dJ) <: Function) &&
      all(@. typeof(problem.analytic_dC) <: Function)) ? NoAutoDiff : WithAutoDiff;

    params = (;debug,γ,reinit_mod,ls_enabled,ls_max_iters,ls_δ_inc,ls_δ_dec,ls_ξ,
               ls_ξ_reduce_coef,ls_ξ_reduce_abs_tol,ls_γ_min,ls_γ_max,os_γ_mult,ls_enable_it)
    new{A}(problem,ls_evolver,vel_ext,projector,history,converged,has_oscillations,params,φ0)
  end
end

get_history(m::HilbertianProjection) = m.history

# Largest boundary displacement of one evolution with the coefficient γ. Only the
#  displacement step uses it, so the default step works with any evolver.
_max_displacement(m::HilbertianProjection,γ) =
  m.projector.params.step_split === :displacement ? get_max_displacement(m.ls_evolver,γ) : nothing

function converged(m::HilbertianProjection)
  return m.converged(m)
end

"""
    default_hp_converged(
      m::Union{HilbertianProjection,AugmentedLagrangian};
      J_tol = 0.2*maximum(get_min_dof_spacing(m.ls_evolver)),
      C_tol = 0.001,
      J_window = 5,
      J_pair_mean = false
    )

Default convergence criterion of `HilbertianProjection`. At an iteration after
`max(10,J_window)`, it returns `true` when the relative change of the objective
against each of the last `J_window` iterations is below `J_tol` and every
constraint satisfies `|C| < C_tol`.

The criterion reads only the objective `J` and the constraints `C` of the
history. `AugmentedLagrangian` records both, so it also accepts an
`AugmentedLagrangian`, and both optimisers can stop with the same criterion.

- `J_window = 5`: Number of previous iterations that the objective is compared with.
- `J_pair_mean = false`: Use the mean objective of two consecutive iterations,
  `(Jₖ + Jₖ₋₁)/2`, instead of `Jₖ`. This removes an oscillation of the objective
  with a period of two iterations from the criterion.

The defaults give the original criterion. Other values are passed with
`converged = m -> default_hp_converged(m; J_window = 20, J_pair_mean = true)`.
"""
function default_hp_converged(
  m::Union{HilbertianProjection,AugmentedLagrangian};
  J_tol = 0.2*maximum(get_min_dof_spacing(m.ls_evolver)),
  C_tol = 0.001,
  J_window = 5,
  J_pair_mean = false
)
  h  = m.history
  it = get_last_iteration(h)
  if it <= max(10,J_window)
    return false
  end

  # Objective of iteration k: Jₖ, or the mean of a pair of iterations (Jₖ + Jₖ₋₁)/2
  objective(k) = J_pair_mean ? (h[:J,k] + h[:J,k-1])/2 : h[:J,k]
  Ji, Ci = objective(it), h[:C,it]
  A = all(k -> abs(Ji - objective(k))/abs(Ji) < J_tol, it-J_window:it)
  B = all(C -> abs(C) < C_tol, Ci)
  return A && B
end

function default_has_oscillations(m::HilbertianProjection,os_it;
    itlength=50,itstart=2itlength)
  h  = m.history
  it = get_last_iteration(h)
  if it < itstart || it < os_it + itlength + 1
    return false
  end

  J = h[:J]
  J_osc = ~isnan(_zerocrossing_period(J[it-itlength+1:it+1]));
  C = h[:C,it-itlength+1:it+1]
  C_osc = all(x->~isnan(_zerocrossing_period(x)),C);

  return J_osc && C_osc
end

# 0th iteration
function Base.iterate(m::HilbertianProjection)
  history, params = m.history, m.params
  φh = m.φ0
  V_φ = get_ls_space(m.ls_evolver)
  uhd = zero(V_φ)

  ## Reinitialise as SDF
  _, reinit_cache = reinit!(m.ls_evolver,φh)

  ## Compute FE problem and shape derivatives
  J, C, dJ, dC = Gridap.evaluate!(m.problem,φh)
  uh  = get_state(m.problem)
  vel = copy(get_free_dof_values(φh))
  φ_tmp = copy(vel)

  ## Hilbertian extension-regularisation
  project!(m.vel_ext,dJ,V_φ,uhd)
  project!(m.vel_ext,dC,V_φ,uhd)
  θ = update_descent_direction!(m.projector,dJ,C,dC,m.vel_ext.K,V_φ;
    max_displacement=_max_displacement(m,params.γ))

  # Update history and build state
  push!(history,(J,C...,params.γ))
  state = (;it=1,J,C,θ,dJ,dC,uh,φh,uhd,vel,φ_tmp,params.γ,os_it=-1,
    reinit_cache,evo_cache=nothing)
  vars  = params.debug ? (0,uh,φh,state) : (0,uh,φh)
  return vars, state
end

# ith iteration
function Base.iterate(m::HilbertianProjection,state)
  it,J,C,θ,dJ,dC,uh,φh,uhd,vel,φ_tmp,γ,os_it,reinit_cache,evo_cache = state
  history,params = m.history,m.params

  ## Periodicially call GC
  iszero(it % 50) && GC.gc();

  ## Check stopping criteria
  if finished(m)
    return nothing
  end

  ## Oscillation detection
  if (γ > 0.001) && m.has_oscillations(m,os_it)
    os_it = it + 1
    γ    *= params.os_γ_mult
    print_msg(m.history,"   Oscillations detected, reducing γ to $(γ)\n",color=:yellow)
  end

  ## Line search
  U_reg = m.vel_ext.U_reg
  V_φ = get_ls_space(m.ls_evolver)
  interpolate!(FEFunction(U_reg,θ),vel,V_φ)
  J, C, dJ, dC, γ, reinit_cache, evo_cache = _linesearch!(m,state,γ)

  ## Hilbertian extension-regularisation
  project!(m.vel_ext,dJ,V_φ,uhd)
  project!(m.vel_ext,dC,V_φ,uhd)
  θ = update_descent_direction!(m.projector,dJ,C,dC,m.vel_ext.K,V_φ;
    max_displacement=_max_displacement(m,γ))

  ## Update history and build state
  push!(history,(J,C...,γ))
  uh = get_state(m.problem)
  state = (;it=it+1, J, C, θ, dJ, dC, uh, φh, uhd, vel, φ_tmp,
    γ, os_it, reinit_cache, evo_cache)
  vars  = params.debug ? (it,uh,φh,state) : (it,uh,φh)
  return vars, state
end

function _linesearch!(m::HilbertianProjection{WithAutoDiff},state,γ)
  it,J,C,θ,dJ,dC,uh,φh,uhd,vel,φ_tmp,_,os_it,reinit_cache,evo_cache = state

  params = m.params; history = m.history
  ls_enabled, ls_enable_it = params.ls_enabled, params.ls_enable_it; reinit_mod = params.reinit_mod
  ls_max_iters,δ_inc,δ_dec = params.ls_max_iters,params.ls_δ_inc,params.ls_δ_dec
  ξ, ξ_reduce, ξ_reduce_tol = params.ls_ξ, params.ls_ξ_reduce_coef, params.ls_ξ_reduce_abs_tol
  γ_min, γ_max = params.ls_γ_min,params.ls_γ_max

  ls_it = 0; done = false
  φ = get_free_dof_values(φh); copy!(φ_tmp,φ)
  while !done && (ls_it <= ls_max_iters)
    # Advect  & Reinitialise
    _,evo_cache = evolve!(m.ls_evolver,φ,vel,γ,evo_cache)
    if iszero(it % reinit_mod)
      _,reinit_cache = reinit!(m.ls_evolver,φ,reinit_cache)
    end

    (~ls_enabled || (it <= ls_enable_it)) && break
    ls_it += 1;

    # Calcuate new objective and constraints
    J_interm, C_interm = evaluate_functionals!(m.problem,φh)

    # Reduce line search parameter if constraints close to saturation
    _ξ = all(Ci -> abs(Ci) < ξ_reduce_tol, C_interm) ? ξ*ξ_reduce : ξ

    # Accept/reject
    if (J_interm < J + _ξ*abs(J)) || (γ <= γ_min)
      γ = min(δ_inc*γ, γ_max)
      done = true
      print_msg(history,"  Accepted iteration with γ = $(γ) \n";color=:yellow)
    else
      γ = max(δ_dec*γ, γ_min)
      copy!(φ,φ_tmp)
      print_msg(history,"  Reject iteration with γ = $(γ) \n";color=:red)
    end
  end

  ## Calculate objective, constraints, and shape derivatives after line search
  J, C, dJ, dC = Gridap.evaluate!(m.problem,φh)

  return J, C, dJ, dC, γ, reinit_cache, evo_cache
end

function _linesearch!(m::HilbertianProjection{NoAutoDiff},state,γ)
  it,J,C,θ,dJ,dC,uh,φh,uhd,vel,φ_tmp,_,os_it,reinit_cache,evo_cache = state

  params = m.params; history = m.history
  ls_enabled, ls_enable_it = params.ls_enabled, params.ls_enable_it; reinit_mod = params.reinit_mod
  ls_max_iters,δ_inc,δ_dec = params.ls_max_iters,params.ls_δ_inc,params.ls_δ_dec
  ξ, ξ_reduce, ξ_reduce_tol = params.ls_ξ, params.ls_ξ_reduce_coef, params.ls_ξ_reduce_abs_tol
  γ_min, γ_max = params.ls_γ_min,params.ls_γ_max

  ls_it = 0; done = false
  φ = get_free_dof_values(φh); copy!(φ_tmp,φ)
  while !done && (ls_it <= ls_max_iters)
    # Advect  & Reinitialise
    _,evo_cache = evolve!(m.ls_evolver,φ,vel,γ,evo_cache)
    if iszero(it % reinit_mod)
      _,reinit_cache = reinit!(m.ls_evolver,φ,reinit_cache)
    end

    # Check enabled
    if ~ls_enabled || (it <= ls_enable_it)
      J, C, dJ, dC = Gridap.evaluate!(m.problem,φh)
      return J, C, dJ, dC, γ, reinit_cache, evo_cache
    end
    ls_it += 1;

    # Calcuate new objective and constraints
    J_interm, C_interm, dJ_interm, dC_interm = Gridap.evaluate!(m.problem,φh)

    # Reduce line search parameter if constraints close to saturation
    _ξ = all(Ci -> abs(Ci) < ξ_reduce_tol, C_interm) ? ξ*ξ_reduce : ξ

    # Accept/reject
    if (J_interm < J + _ξ*abs(J)) || (γ <= γ_min)
      γ = min(δ_inc*γ, γ_max)
      done = true
      print_msg(history,"  Accepted iteration with γ = $(γ) \n";color=:yellow)
      J, C, dJ, dC = J_interm, C_interm, dJ_interm, dC_interm
    else
      γ = max(δ_dec*γ, γ_min)
      copy!(φ,φ_tmp)
      print_msg(history,"  Reject iteration with γ = $(γ) \n";color=:red)
    end
  end

  return J, C, dJ, dC, γ, reinit_cache, evo_cache
end

function debug_print(orthog,dV,dC,dC_orthog,K,P,nullity,debug_code,debug)
  if debug
    orth_norm = 0.0
    for i = 1:length(dC)
      mul!(P,K,dC_orthog[i])
      for j = i+1:length(dC)
        orth_norm = max(orth_norm,abs(dot(dC_orthog[j],P)))
      end
    end
    mul!(P,K,dV)
    proj_norm = maximum(map(dCi -> dot(dCi,P),dC_orthog))
    if i_am_main(local_views(P))
      println("  ↱----------------------------------------------------------↰")
      print("                   ")
      printstyled("Hilbertian Projection Method\n\n",color=:yellow,underline=true);
      println("      -->         Orthog. method: $(typeof(orthog))");
      @printf("      --> Orthogonality inf-norm: %e\n",orth_norm)
      @printf("      -->    Projection inf-norm: %e\n",proj_norm)
      println("      -->          Basis nullity: ",nullity)
      if iszero(debug_code)
        println("      --> Constraints satisfied: ∑α² ≈ 0.")
      elseif isone(debug_code)
        println("      -->            ∑α² > α_max: scaling λ")
      elseif isequal(debug_code,2)
        println("      -->            ∑α² < α_max: scaling λ")
      elseif isequal(debug_code,3)
        println("      -->      Displacement step: no bounds on ∑α²")
      end
      print("  ↳----------------------------------------------------------↲\n")
    end
  end
end
