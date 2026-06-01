# lau-renormalization-agents

**Wilson's renormalization group applied to agent systems — coarse-graining agent behavior reveals universal structure.**

When you zoom out from individual agent decisions, collective behavior emerges. The renormalization group (RG) tracks how agent dynamics change under coarse-graining. Fixed points of the RG flow correspond to universal behavior classes — different micro-dynamics, same macro behavior.

111 tests · MIT license · pure Rust · zero unsafe

---

## What This Does

| Module | Concept | What you get |
|---|---|---|
| `agent` | Individual agents and populations | State vectors, interaction matrices, lattice populations |
| `coarse_graining` | Merge agent groups into effective agents | Mean, weighted mean, majority vote, decimation, variance-weighted |
| `effective_hamiltonian` | H_eff = Σ Kᵢ Oᵢ(s_eff) | Coupling constants, beta functions, rescaling |
| `rg_flow` | Trajectory in coupling space under repeated rescaling | Flow steps, convergence detection, flow visualization |
| `operators` | Relevant / irrelevant / marginal perturbations | Eigenvalue classification, scaling dimensions, operator spectra |
| `fixed_points` | K* where R_b(K*) = K* | Gaussian, trivial, Wilson-Fisher; stable / unstable / saddle / critical |
| `kadanoff` | Explicit block-spin transformation | Block averaging, Ising recursion, critical coupling |
| `wilson_rg` | Full Wilson RG pipeline | End-to-end: population → flow → fixed points → universality class |
| `universality` | Universality classes | Ising, XY, Heisenberg, Mean Field + agent-specific: herding, flocking, consensus |
| `epsilon_expansion` | Perturbative RG near d = 4 | Critical exponents (ν, η, γ, α, β, δ) at one-loop and two-loop |

---

## Key Idea

> Kenneth Wilson's Nobel Prize insight: **physics at different scales is connected by a flow in parameter space**. Near a fixed point, only a few "relevant" parameters matter — all the microscopic details wash out into a *universality class*.

This crate applies that idea to agents. Take a population of interacting agents, coarse-grain them (merge blocks, rescale), and trace the RG flow. The fixed points tell you what macro behaviors are possible. The operator spectrum tells you which parameters you can tune and which ones don't matter.

---

## Install

```toml
[dependencies]
lau-renormalization-agents = { git = "https://github.com/SuperInstance/lau-renormalization-agents" }
```

Requires Rust 2021 edition. Dependencies: `nalgebra`, `serde`, `serde_json`.

---

## Quick Start

### Full Wilson RG analysis

```rust
use lau_renormalization_agents::{
    AgentPopulation, WilsonRGConfig, wilson_rg_analysis,
};

// Create a 1D chain of 64 agents with coupling J = 0.5
let population = AgentPopulation::chain(64, 1, 0.5);

let config = WilsonRGConfig::default();
let analysis = wilson_rg_analysis(&population, &config);

println!("flow converged: {}", analysis.flow.converged);
println!("fixed points: {:?}", analysis.fixed_points.len());
println!("universality: {:?}", analysis.universality_class);
```

### Coarse-graining a population

```rust
use lau_renormalization_agents::{
    AgentPopulation, CoarseGrainStrategy, coarse_grain,
};

let pop = AgentPopulation::fully_connected(100, 2, 0.3);
let cg = coarse_grain(&pop, 5, &CoarseGrainStrategy::Mean);
println!("{} agents → {} effective agents", pop.len(), cg.agents.len());
println!("variance retained: {:.3}", cg.retained_variance);
```

### Computing critical exponents

```rust
use lau_renormalization_agents::CriticalExponents;

// Ising (n=1) in d=3 → ε = 1
let exponents = CriticalExponents::one_loop(1.0, 1);
println!("ν = {:.4}  η = {:.4}  γ = {:.4}", exponents.nu, exponents.eta, exponents.gamma);
println!("α = {:.4}  β = {:.4}  δ = {:.4}", exponents.alpha, exponents.beta_m, exponents.delta);
```

### Classifying universality

```rust
use lau_renormalization_agents::{UniversalityClass, classify_agent_system, FixedPoint};
use nalgebra::DVector;

let fp = FixedPoint::wilson_fisher(1.0);
let result = classify_agent_system(&fp, 3);
println!("class: {:?}", result.class);
println!("exponents: ν = {:.4}", result.exponents.nu);
```

---

## API Reference

### Agent Model

**`Agent`** — individual agent with state vector and coupling parameters.
- `Agent::new(state, couplings, agent_type)` — full constructor.
- `Agent::with_state_dim(dim, agent_type)` — zero-initialized.
- `agent.local_energy()` — self-energy.
- `agent.interaction_energy(&other, coupling)` — pair energy.

**`AgentPopulation`** — a collection of agents on a lattice.
- `AgentPopulation::fully_connected(n, state_dim, coupling)` — mean-field.
- `AgentPopulation::chain(n, state_dim, coupling)` — 1D nearest-neighbor.
- `AgentPopulation::square_lattice(l, state_dim, coupling)` — 2D grid.
- `pop.total_energy()` — sum of all local + interaction energies.
- `pop.magnetization()` — mean state vector.

### Coarse-Graining

**`CoarseGrainStrategy`** — how to merge agent blocks:
- `Mean` — arithmetic average.
- `WeightedMean(weights)` — weighted average.
- `Majority` — sign of the mean (discrete).
- `Decimation` — keep first agent in each block.
- `VarianceWeighted` — inverse-variance weighting.

**`coarse_grain(population, block_size, strategy)` → `CoarseGrainedPopulation`**:
- `agents` — the effective agents.
- `block_assignments` — mapping from original to block indices.
- `retained_variance` — fraction of variance preserved.

### Effective Hamiltonian

**`EffectiveHamiltonian`** — the coarse-grained energy function H_eff = Σ Kᵢ Oᵢ.
- `EffectiveHamiltonian::new(spatial_dim, field_components)` — minimal (mass + φ⁴).
- `EffectiveHamiltonian::ising(j, h)` — Ising-like.
- `EffectiveHamiltonian::mean_field(k, n)` — fully connected.
- `h.evaluate(&field)` — compute H for a given configuration.
- `h.rescale(b)` — apply RG rescaling by factor `b`.
- `h.beta_functions()` → `Vec<(String, f64)>` — the β functions ∂K/∂ln(b).
- `h.coupling_vector()` / `h.set_coupling_vector(...)` — vectorized access.

### RG Flow

**`compute_rg_flow(&hamiltonian, &config)` → `RGFlowTrajectory`**:
- `steps` — each step's couplings, β values, and deltas.
- `converged` — did the flow reach a fixed point?
- `convergence_step` — when (if ever).
- `initial` / `final_couplings`.

**`RGFlowConfig`**:
- `scale_factor` — rescaling per step (default 2.0).
- `max_steps` — cap (default 100).
- `tolerance` — convergence threshold (default 1e-8).
- `dt` — integration step size (default 0.01).

### Operators

**`Operator`** — a perturbation near a fixed point.
- `Operator::new(name, eigenvalue, tolerance)` — auto-classifies relevance.
- `Operator::temperature(eigenvalue)` — the temperature operator (relevant).
- `op.relevance` → `Relevance::Relevant | Irrelevant | Marginal | MarginallyRelevant | MarginallyIrrelevant`.
- `OperatorSpectrum::from_eigenvalues(...)` — build the full spectrum.

**Classification**: eigenvalue λ > 1 → relevant, λ < 1 → irrelevant, λ ≈ 1 → marginal.

### Fixed Points

**`FixedPoint`** — a coupling vector K* where R_b(K*) = K*.
- `FixedPoint::gaussian(n)` — all couplings zero.
- `FixedPoint::trivial(temperature, n)` — ordered (T=0) or disordered (T=∞).
- `FixedPoint::wilson_fisher(epsilon)` — the non-trivial fixed point in d = 4 − ε.
- `fp.classify(eigenvalues, tolerance)` → `FixedPointType` (Stable / Unstable / Saddle / Critical).
- `fp.n_relevant(tolerance)` / `fp.n_irrelevant(tolerance)` — count directions.
- `fp.basin_radius_estimate()` — heuristic radius of attraction.

**`find_fixed_point_iterative(&hamiltonian, &config)`** — numerical search.

### Kadanoff Transformation

**`kadanoff_step(&population, &config)` → `KadanoffStep`**:
- Block-spin transformation: divide into blocks, average, rescale.
- Returns the effective Hamiltonian and coupling ratio.

**`kadanoff_full(&population, &config, max_steps)` → `Vec<KadanoffStep>`** — repeated application.

**`ising_recursion(k, block_factor, dim)`** — exact Ising RG recursion relation.
**`find_critical_coupling(block_factor, dim, tolerance)`** — where the recursion has a fixed point.

### Wilson RG

**`wilson_rg_analysis(&population, &config)` → `WilsonRGAnalysis`** — the full pipeline:
1. Build effective Hamiltonian from the population.
2. Compute RG flow.
3. Extract fixed points.
4. Compute operator spectrum at the critical fixed point.
5. Classify universality.

**`momentum_shell_rg(&hamiltonian, &config)`** — momentum-shell integration variant.

### Universality

**`UniversalityClass`** — known classes:
- `MeanField`, `Ising` (n=1), `XY` (n=2), `Heisenberg` (n=3), `On(n)`.
- `Percolation`.
- `AgentHerding`, `AgentFlocking`, `AgentConsensus`.
- `Custom { name, n_components, symmetry_group }`.

- `class.critical_exponents(d)` → `CriticalExponents`.
- `class.upper_critical_dimension()` / `lower_critical_dimension()`.

**`classify_agent_system(&fixed_point, d)` → `ClassificationResult`**.

**`UniversalityRegistry::standard(d)`** — look up known classes by dimension.

### Epsilon Expansion

**`CriticalExponents`**:
- `CriticalExponents::one_loop(epsilon, n)` — one-loop ε-expansion.
- `CriticalExponents::two_loop(epsilon, n)` — two-loop correction.
- Fields: `nu`, `eta`, `gamma`, `alpha`, `beta_m`, `delta`, `epsilon`, `n_components`, `order`.
- `exponents.scaling_relations_satisfied()` — verify ε = 2 − dν, etc.
- `exponents.hyperscaling(d)` — check 2 − α = dν.

---

## How It Works

1. **Agent population**: Agents live on a lattice (1D chain, 2D grid) or fully-connected graph. Each has a state vector and coupling parameters.

2. **Coarse-graining**: Block agents together using the chosen strategy. The effective state of each block replaces its members. Interactions are averaged accordingly.

3. **Effective Hamiltonian**: After coarse-graining, the effective energy function has renormalized coupling constants K' = R_b(K). The beta functions ∂K/∂ln(b) track how couplings flow.

4. **RG flow**: Repeatedly rescale. The trajectory in coupling space either converges to a fixed point (universal behavior) or diverges (phase transition).

5. **Fixed point analysis**: At a fixed point, compute the linearized RG transformation. Eigenvalues classify directions as relevant (grows), irrelevant (shrinks), or marginal.

6. **Critical exponents**: Via the ε-expansion (ε = d_c − d, where d_c is the upper critical dimension), compute ν, η, γ, etc. as power series in ε.

7. **Universality classification**: Match the computed critical exponents against known universality classes.

---

## The Math

### Renormalization Group

The **RG transformation** R_b maps coupling constants K → K' = R_b(K) by integrating out short-distance degrees of freedom and rescaling. A **fixed point** K* satisfies R_b(K*) = K*. The **beta function** is β(K) = dK/d(ln b).

### Relevant / Irrelevant / Marginal

Near a fixed point, perturbations evolve as δKᵢ' = λᵢ δKᵢ where λᵢ are eigenvalues of the linearized RG. If |λᵢ| > 1, the perturbation is **relevant** (grows under coarse-graining, changes macro behavior). If |λᵢ| < 1, it's **irrelevant** (washes out).

### Critical Exponents

Near a critical point, thermodynamic quantities follow power laws with **universal** exponents:
- Correlation length: ξ ∼ |t|^{−ν}
- Susceptibility: χ ∼ |t|^{−γ}
- Specific heat: C ∼ |t|^{−α}
- Order parameter: M ∼ (−t)^{β}
- Critical isotherm: M ∼ h^{1/δ}
- Correlation function: G(r) ∼ r^{−(d−2+η)}

Scaling relations: γ = ν(2−η), α = 2 − dν, β = ν(d−2+η)/2, δ = (d+2−η)/(d−2+η).

### Wilson-Fisher Fixed Point

In d = 4 − ε dimensions, the φ⁴ theory has a non-trivial fixed point at g* = 8π²ε/(n+8) to one-loop order. For ε = 0 (d = 4), this merges with the Gaussian fixed point (mean-field theory).

### Kadanoff Block Spin

Divide the lattice into blocks of size b^d. Assign each block an effective spin S' = f({sᵢ}) where f is the majority rule or mean. The effective coupling J' between blocks satisfies J' = J'(J). For the 1D Ising model: J' = atanh(tanh(J)²) (exact decimation).

### Epsilon Expansion

Expand critical exponents as power series in ε = 4 − d:
- ν = 1/2 + (n+2)ε/[4(n+8)] + O(ε²)
- η = 0 + (n+2)ε²/[2(n+8)²] + O(ε³)
- γ = ν(2−η)

---

## License

MIT
