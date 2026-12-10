module CutFEMEvolveTest
using Test

using GridapTopOpt
using Gridap, Gridap.Geometry, Gridap.Adaptivity
using GridapEmbedded

include("LegacyCutFEMEvolver.jl")

order = 1
n = 50
_model = CartesianDiscreteModel((0,1,0,1),(n,n))
cd = Gridap.Geometry.get_cartesian_descriptor(_model)
base_model = UnstructuredDiscreteModel(_model)
ref_model = refine(base_model, refinement_method = "barycentric")
model = ref_model.model
h = maximum(cd.sizes)

Ω = Triangulation(model)
dΩ = Measure(Ω,2*order)
reffe_scalar = ReferenceFE(lagrangian,Float64,order)
V_φ = TestFESpace(model,reffe_scalar)

φh = interpolate(x->-sqrt((x[1]-0.5)^2+(x[2]-0.5)^2)+0.25,V_φ)

Ωs = EmbeddedCollection(model,φh) do cutgeo,_,_
  Γ = EmbeddedBoundary(cutgeo)
  Γg = GhostSkeleton(cutgeo)
  (;
    :Γ  => Γ,
    :dΓ => Measure(Γ,2*order),
    :n_Γ  => get_normal_vector(Γ), # Note, need to recompute inside obj/constraints to compute derivs
    :Γg => Γg,
    :dΓg => Measure(Γg,2*order),
    :n_Γg => get_normal_vector(Γg)
  )
end

ls_evo = CutFEMEvolver(V_φ,dΩ,h;correct_ls = true,max_steps=10,γg = 0.1)
ls_evo_legacy = LegacyCutFEMEvolver(V_φ,Ωs,dΩ,h;correct_ls = true,max_steps=10,γg = 0.1)
ls_reinit = StabilisedReinitialiser(V_φ,dΩ,h)
evo = LevelSetEvolution(ls_evo,ls_reinit)
evo_legacy = LevelSetEvolution(ls_evo_legacy,ls_reinit)

φ0 = copy(get_free_dof_values(φh))
φh0 = FEFunction(V_φ,φ0)
φ_legacy = copy(get_free_dof_values(φh))
φh_legacy = FEFunction(V_φ,φ_legacy)

velh = interpolate(x->-1,V_φ)
_,cache = evolve!(evo,φh,velh,0.1);
evolve!(evo_legacy,φh_legacy,velh,0.1);

# Legacy
@test get_free_dof_values(φh_legacy) ≈ get_free_dof_values(φh)

# Expected
Δt = 0.1*h
φh_expected_lsf = interpolate(x->-sqrt((x[1]-0.5)^2+(x[2]-0.5)^2)+0.25+evo.evolver.params.max_steps*Δt,V_φ)

# Test advected LSF mataches expected LSF
L2error(u) = sqrt(sum(∫(u ⋅ u)dΩ))
@test L2error(φh_expected_lsf-φh) < 1e-3

# # Test advected LSF mataches original LSF when going backwards
velh = interpolate(x->1,V_φ)
evolve!(evo,φh,velh,0.1,cache)
@test L2error(φh0-φh) < 1e-4

# Check correct_ls_tol: with zero velocity only the correction changes φ
velh_zero = interpolate(x->0.0,V_φ)
k = argmin(abs.(φ0))
evolver = CutFEMEvolver(V_φ,dΩ,h;correct_ls_tol=1e-6,max_steps=1)
φh_tol = FEFunction(V_φ,copy(φ0))
get_free_dof_values(φh_tol)[k] = -1e-8
_,cache_tol = evolve!(evolver,φh_tol,velh_zero,0.1)
@test get_free_dof_values(φh_tol)[k] ≈ -1e-6
get_free_dof_values(φh_tol)[k] = -1e-8
evolve!(evolver,φh_tol,velh_zero,0.1,cache_tol)
@test get_free_dof_values(φh_tol)[k] ≈ -1e-6

# A linear φ with |∇φ| = 1 and the constant velocity -1. The evolution then has the exact solution
# φ + t, the stabilisation term vanishes for a linear φ, and Crank-Nicolson is exact for a constant
# rate. With a large γ*hmin, the evolution still takes exactly max_steps steps, so it adds
# s = max_steps*γ*hmin to every DOF. A loop that compares the accumulated time with the absolute
# tolerance 100*eps() takes one step more here, which adds s/2. The linear solves with this large
# time step have a larger round-off, so the tolerance is 1e-4*s.
φh_plane = interpolate(x->x[1]-0.371,V_φ)
φ_plane = copy(get_free_dof_values(φh_plane))
evolver = CutFEMEvolver(V_φ,dΩ,h;max_steps=2)
evolve!(evolver,φh_plane,interpolate(x->-1.0,V_φ),1e4)
s = 2*1e4*evolver.params.hmin
@test maximum(abs,get_free_dof_values(φh_plane) - φ_plane .- s) < 1e-4*s

# get_max_displacement: the same evolution with a small γ*hmin adds get_max_displacement to every
# DOF, up to the round-off of the linear solves. The zero level set lies between the DOFs (x = 0.371
# before and 0.351 after), so correct_ls! moves no DOF.
φh_plane = interpolate(x->x[1]-0.371,V_φ)
φ_plane = copy(get_free_dof_values(φh_plane))
evolver = CutFEMEvolver(V_φ,dΩ,h;max_steps=10)
evolve!(evolver,φh_plane,interpolate(x->-1.0,V_φ),0.1)
s = GridapTopOpt.get_max_displacement(evolver,0.1)
@test maximum(abs,get_free_dof_values(φh_plane) - φ_plane .- s) < 1e-10
@test GridapTopOpt.get_max_displacement(LevelSetEvolution(evolver,ls_reinit),0.1) == s

# writevtk(
#   Ω,"results/test_evolve",
#   cellfields=[
#   "φh0"=>φh0,"|∇φh0|"=>norm ∘ ∇(φh0),
#   "φh_advect"=>φh,"|∇φh_advect|"=>norm ∘ ∇(φh),
#   "φh_expected_lsf"=>φh_expected_lsf
#   ]
# )

end