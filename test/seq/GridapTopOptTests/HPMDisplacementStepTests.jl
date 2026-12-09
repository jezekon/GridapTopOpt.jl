module HPMDisplacementStepTests
using Test

using LinearAlgebra
using Gridap, GridapTopOpt
using GridapTopOpt: HPModifiedGramSchmidt, project_θ!, displacement_step!, get_max_displacement

"""
  (Serial) Displacement step of the Hilbertian projection method (`step_split = :displacement`).

  The problem is the minimum thermal compliance problem of ThermalComplianceHPMTests.jl
  on the domain L × L. Every length of the problem scales with L.
"""
function thermal_optimiser(L;step_split,vf=0.4,γ=0.1,λ=0.5,maxiter=1000)
  ## Parameters
  order = 1
  xmax = ymax = L
  prop_Γ_N = 0.2
  prop_Γ_D = 0.2
  dom = (0,xmax,0,ymax)
  el_size = (10,10)
  γ_reinit = 0.5
  max_steps = floor(Int,order*minimum(el_size)/10)
  tol = L/(5*order^2)/minimum(el_size)
  κ = 1
  η_coeff = 2
  α_coeff = 4max_steps*0.1

  ## FE Setup
  model = CartesianDiscreteModel(dom,el_size)
  el_Δ = get_el_Δ(model)
  f_Γ_D(x) = (x[1] ≈ 0.0 && (x[2] <= ymax*prop_Γ_D + eps() ||
      x[2] >= ymax-ymax*prop_Γ_D - eps()))
  f_Γ_N(x) = (x[1] ≈ xmax && ymax/2-ymax*prop_Γ_N/2 - eps() <= x[2] <=
      ymax/2+ymax*prop_Γ_N/2 + eps())
  update_labels!(1,model,f_Γ_D,"Gamma_D")
  update_labels!(2,model,f_Γ_N,"Gamma_N")

  ## Triangulations and measures
  Ω = Triangulation(model)
  Γ_N = BoundaryTriangulation(model,tags="Gamma_N")
  dΩ = Measure(Ω,2*order)
  dΓ_N = Measure(Γ_N,2*order)
  vol_D = sum(∫(1)dΩ)

  ## Spaces
  reffe_scalar = ReferenceFE(lagrangian,Float64,order)
  V = TestFESpace(model,reffe_scalar;dirichlet_tags=["Gamma_D"])
  U = TrialFESpace(V,0.0)
  V_φ = TestFESpace(model,reffe_scalar)
  V_reg = TestFESpace(model,reffe_scalar;dirichlet_tags=["Gamma_N"])
  U_reg = TrialFESpace(V_reg,0)

  ## Create FE functions: the level-set function of the unit square, scaled by L
  φ_unit = initial_lsf(4,0.2)
  φh = interpolate(x -> L*φ_unit(x/L),V_φ)

  ## Interpolation and weak form
  interp = SmoothErsatzMaterialInterpolation(η = η_coeff*maximum(el_Δ))
  I,H,DH,ρ = interp.I,interp.H,interp.DH,interp.ρ

  a(u,v,φ) = ∫((I ∘ φ)*κ*∇(u)⋅∇(v))dΩ
  l(v,φ) = ∫(v)dΓ_N

  ## Optimisation functionals
  J(u,φ) = ∫((I ∘ φ)*κ*∇(u)⋅∇(u))dΩ
  dJ(q,u,φ) = ∫(κ*∇(u)⋅∇(u)*q*(DH ∘ φ)*(norm ∘ ∇(φ)))dΩ
  Vol(u,φ) = ∫(((ρ ∘ φ) - vf)/vol_D)dΩ
  dVol(q,u,φ) = ∫(-1/vol_D*q*(DH ∘ φ)*(norm ∘ ∇(φ)))dΩ

  ## Finite difference solver and level set function
  evo = FiniteDifferenceEvolver(FirstOrderStencil(2,Float64),model,V_φ;max_steps)
  reinit = FiniteDifferenceReinitialiser(FirstOrderStencil(2,Float64),model,V_φ;tol,γ_reinit)
  ls_evo = LevelSetEvolution(evo,reinit)

  ## Setup solver and FE operators
  state_map = AffineFEStateMap(a,l,U,V,V_φ)
  pcfs = PDEConstrainedFunctionals(J,[Vol],state_map,analytic_dJ=dJ,analytic_dC=[dVol])

  ## Hilbertian extension-regularisation problems
  α = α_coeff*maximum(el_Δ)
  a_hilb(p,q) = ∫(α^2*∇(p)⋅∇(q) + p*q)dΩ
  vel_ext = VelocityExtension(a_hilb,U_reg,V_reg)

  ## Optimiser
  optimiser = HilbertianProjection(pcfs,ls_evo,vel_ext,φh;
    γ,λ,step_split,maxiter,constraint_names=[:Vol])
  return optimiser, ls_evo
end

# θ of iteration 0, φ/L after iteration 1 and θ of iteration 1 of the thermal problem
#  near the target volume
function first_iterations(L,step_split)
  optimiser, _ = thermal_optimiser(L;step_split,vf=0.63)
  _, state = iterate(optimiser)
  θ_0 = copy(state.θ)
  _, state = iterate(optimiser,state)
  return θ_0, get_free_dof_values(state.φh)/L, copy(state.θ)
end

# Displacement step for the objective sensitivity g and the constraint sensitivities v
#  in the inner product K. Returns θ, the projected objective direction ĝ and max|c|.
function small_step(K,g,v,C,λ,s)
  orthog = HPModifiedGramSchmidt()
  cache = Gridap.Arrays.return_cache(orthog,v,K)
  v_orthog, normsq, _ = Gridap.Arrays.evaluate!(cache,orthog,v,K)
  θ, P = copy(g), similar(g)
  project_θ!(θ,v_orthog,normsq,K,P)
  ĝ = copy(θ)
  θ, max_c = displacement_step!(θ,C,v_orthog,v,normsq,K,P,λ,s)
  return θ, ĝ, max_c
end

## The split on a small problem
# The Gauss-Newton correction w = V*((VᵀKV) \ C) is computed here without the
#  Gram-Schmidt orthogonalisation of the optimiser.
K = [4.0 1 0 0 0 0; 1 3 1 0 0 0; 0 1 5 1 0 0; 0 0 1 4 1 0; 0 0 0 1 3 1; 0 0 0 0 1 2]
v = [[1.0,0.5,-0.2,0.3,0.1,0.0],[0.2,-0.4,1.0,0.1,-0.3,0.5]]
V = hcat(v...)
g = [0.3,-1.0,0.4,0.8,-0.2,0.6]
C = [0.01,-0.02]
w = V*((V'*K*V) \ C)
λ, s = 0.5, 0.2

# Both parts: θ = (λ/s)*w + a*ĝ with a > 0 and max|θ| = 1, so s*(vᵢ⋅θ) = λ*Cᵢ
θ, ĝ, max_c = small_step(K,g,v,C,λ,s)
@test max_c ≈ λ*maximum(abs,w)/s
@test max_c < 1
@test maximum(abs,θ) ≈ 1
a = dot(θ - λ/s*w,ĝ)/dot(ĝ,ĝ)
@test a > 0
@test θ ≈ λ/s*w + a*ĝ
@test s*(V'*K*θ) ≈ λ*C

# Only the constraints: for max|c| ≥ 1, θ = w/max|w|
θ, _, max_c = small_step(K,g,v,C,λ,1e-3)
@test max_c >= 1
@test θ ≈ w/maximum(abs,w)

# A linearly dependent constraint, v₃ = 2v₁ and C₃ = 2C₁, has a zero norm after the
#  orthogonalisation. The step still corrects all three constraints by the fraction λ.
v_dep = [v...,2*v[1]]
C_dep = [C...,2*C[1]]
θ, _, _ = small_step(K,g,v_dep,C_dep,λ,s)
@test maximum(abs,θ) ≈ 1
@test s*(hcat(v_dep...)'*K*θ) ≈ λ*C_dep

# No objective part: for ĝ = 0, θ = w/max|w|, and for ĝ = 0 and C = 0, θ = 0
θ, _, _ = small_step(K,zero(g),v,C,λ,s)
@test θ ≈ w/maximum(abs,w)
θ, _, max_c = small_step(K,zero(g),v,zero(C),λ,s)
@test iszero(max_c) && all(iszero,θ)

# No constraint part: for C = 0, θ = ĝ/max|ĝ|
θ, ĝ, max_c = small_step(K,g,v,zero(C),λ,s)
@test iszero(max_c)
@test θ ≈ ĝ/maximum(abs,ĝ)

# A NaN in the objective sensitivity is passed on to θ
θ, _, _ = small_step(K,[NaN;g[2:end]],v,C,λ,s)
@test any(isnan,θ)

## Largest displacement of the finite difference evolver
# A linear φ with |∇φ| = 1 and the constant velocity -1. The upwind differences are exact
#  for a linear φ, so one evolution adds exactly get_max_displacement to φ. The DOF at
#  x = 1 keeps a zero gradient. Each of the 3 steps carries its effect one DOF further,
#  so the check takes the DOFs more than 3 cells from x = 0 and x = 1.
model = CartesianDiscreteModel((0,1,0,1),(10,10))
V_φ = TestFESpace(model,ReferenceFE(lagrangian,Float64,1))
evo = FiniteDifferenceEvolver(FirstOrderStencil(2,Float64),model,V_φ;max_steps=3)
φh = interpolate(x->x[1]-0.37,V_φ)
φ_0 = copy(get_free_dof_values(φh))
evolve!(evo,φh,interpolate(x->-1.0,V_φ),0.1)
s = get_max_displacement(evo,0.1)
x_dof = get_free_dof_values(interpolate(x->x[1],V_φ))
inside = @. 0.35 < x_dof < 0.65
@test maximum(abs,(get_free_dof_values(φh) - φ_0 .- s)[inside]) < 1e-12

## The split on the thermal problem
# Near the target volume (vf = 0.63), λ*max|w| < s, so θ has both parts: max|θ| = 1 and
#  s*(μ⋅θ) = λ*C, where μ is the constraint sensitivity of the optimiser.
γ = 0.1
optimiser, ls_evo = thermal_optimiser(1.0;step_split=:displacement,vf=0.63,γ)
_, state = iterate(optimiser)
θ, μ, K = state.θ, optimiser.projector.caches[3][1], optimiser.vel_ext.K
s = get_max_displacement(ls_evo,γ)
@test maximum(abs,θ) ≈ 1 rtol=1e-12
@test s*dot(μ,K*θ) ≈ 0.5*state.C[1] rtol=1e-10

# Far from the target (vf = 0.4, C = 0.235), λ*max|w| ≥ s, so θ = w/max|w| lies in the
#  span of μ. The Cauchy-Schwarz inequality for μ and θ then holds with equality, and
#  the step corrects less than λ*C.
optimiser, ls_evo = thermal_optimiser(1.0;step_split=:displacement,γ)
_, state = iterate(optimiser)
θ, μ, K = state.θ, optimiser.projector.caches[3][1], optimiser.vel_ext.K
@test maximum(abs,θ) ≈ 1 rtol=1e-12
@test dot(μ,K*θ)^2 ≈ dot(μ,K*μ)*dot(θ,K*θ) rtol=1e-10
@test 0 < s*dot(μ,K*θ) < 0.5*state.C[1]

## Independence of the length unit
# The problem on the domain L × L with L = 1000 is the problem of L = 1 scaled by L. The
#  initial φ, the tolerance of the reinitialisation, the length in the velocity extension
#  and the smoothing of the material scale with L, and the heat flux stays. The
#  displacement step therefore gives the same θ and φ/L as for L = 1, up to rounding.
#  The default step gives another direction, because ∑α² depends on L.
θ_0, φ_1, θ_1 = first_iterations(1.0,:displacement)
θ_0L, φ_1L, θ_1L = first_iterations(1000.0,:displacement)
@test maximum(abs,θ_0L - θ_0) < 1e-10
@test maximum(abs,φ_1L - φ_1) < 1e-10*maximum(abs,φ_1)
@test maximum(abs,θ_1L - θ_1) < 1e-10

θ_0, = first_iterations(1.0,:hilbertian)
θ_0L, = first_iterations(1000.0,:hilbertian)
@test maximum(abs,θ_0L/maximum(abs,θ_0L) - θ_0/maximum(abs,θ_0)) > 0.1

## Short run
# History of the first run of this test (Julia 1.10, aarch64). J falls in every
#  iteration. C first falls, then increases to about 0.0175. The reinitialisation of
#  this coarse mesh adds 0.001 to 0.009 to C in each iteration. The step removes the
#  fraction λ = 0.5 of C, so C settles near 0.009/0.5.
J_ref = [0.09622288991096303, 0.09532842514774115, 0.09416433253856732,
  0.09284041985020111, 0.09138836331427207, 0.0898437868160405,
  0.08835811946502098, 0.08708936736613737, 0.08610948331679111,
  0.08539832549205281, 0.08491662097998878]
C_ref = [0.005087869527090928, 0.003970131290004139, 0.00506318521177118,
  0.006971205756215876, 0.009392087888177912, 0.012151672375300938,
  0.014723029480821739, 0.01656875832443659, 0.017450568295107993,
  0.01752659844392317, 0.017147262687842963]
optimiser, _ = thermal_optimiser(1.0;step_split=:displacement,vf=0.63,maxiter=10)
for _ in optimiser end
@test optimiser.history[:J,0:10] ≈ J_ref rtol=1e-6
@test optimiser.history[:Vol,0:10] ≈ C_ref rtol=1e-6

end # module
