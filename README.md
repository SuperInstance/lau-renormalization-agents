# lau-renormalization-agents

**Wilson's renormalization group applied to agent systems — coarse-graining agent behavior reveals universal structure.**

A Rust library implementing renormalization group (RG) theory for agent-based systems: coarse-graining, effective Hamiltonians, RG flow, fixed points, operator classification, epsilon expansion, Kadanoff block transformations, Wilson's momentum-shell RG, and universality classification. 111 tests, all passing.

[![111 tests passing](https://img.shields.io/badge/tests-111%20passing-brightgreen)]()

---

## Table of Contents

- [What This Does](#what-this-does)
- [Key Idea](#key-idea)
- [Install](#install)
- [Quick Start](#quick-start)
- [API Reference](#api-reference)
  - [Agent / AgentPopulation](#agent--agentpopulation)
  - [CoarseGrainStrategy / CoarseGrainedPopulation](#coarsegrainstrategy--coarsegrainedpopulation)
  - [EffectiveHamiltonian](#effectivehamiltonian)
  - [RGFlowTrajectory / RGFlowConfig](#rgflowtrajectory--rgflowconfig)
  - [FixedPoint](#fixedpoint)
  - [Operator / OperatorSpectrum](#operator--operatorspectrum)
  - [CriticalExponents (Epsilon Expansion)](#criticalexponents-epsilon-expansion)
  - [Kadanoff Step / Full Transformation](#kadanoff-step--full-transformation)
  - [UniversalityClass / ClassificationResult](#universalityclass--classificationresult)
  - [WilsonRGAnalysis / WilsonRGConfig](#wilsonrganalysis--wilsonrgconfig)
- [How It Works](#how-it-works)
- [The Math](#the-math)
  - [The Renormalization Group](#the-renormalization-group)
  - [Coarse-Graining and Block Spins](#coarse-graining-and-block-spins)
  - [Effective Hamiltonians and Coupling Flow](#effective-hamiltonians-and-coupling-flow)
  - [Fixed Points and Criticality](#fixed-points-and-criticality)
  - [Relevant, Irrelevant, and Marginal Operators](#relevant-irrelevant-and-marginal-operators)
  - [Epsilon Expansion and Critical Exponents](#epsilon-expansion-and-critical-exponents)
  - [Kadanoff Block Transformation](#kadanoff-block-transformation)
  - [Wilson's Momentum-Shell RG](#wilsons-momentum-shell-rg)
  - [Universality Classes](#universality-classes)
  - [Agent Systems as Statistical Mechanics](#agent-systems-as-statistical-mechanics)
- [License](#license)

---

## What This Does

This library applies **renormalization group (RG)** methods — the mathematical framework that explains why wildly different physical systems share the same critical behavior — to **agent-based systems**.

When you zoom out from individual agent decisions, collective behavior emerges. The RG tracks how agent dynamics change under coarse-graining. Fixed points of the RG flow correspond to **universal behavior classes** — independent of microscopic details.

Modules:

- **agent** — Individual agents with state vectors, couplings, and populations on lattices (chain, square, fully-connected)
- **coarse_graining** — Merge groups of agents into single effective agents (mean, weighted, majority, decimation, variance-weighted)
- **effective_hamiltonian** — Effective energy function `H = Σ Kᵢ Oᵢ` with coupling constants that flow under RG
- **rg_flow** — RG flow trajectories, stability matrices, flow speed, eigenvalue classification
- **fixed_points** — Fixed points of RG transformations: Gaussian, trivial, Wilson-Fisher; iterative fixed-point finder
- **operators** — Relevant/irrelevant/marginal perturbations, operator spectra, scaling dimensions
- **epsilon_expansion** — Critical exponents via ε = 4 − d expansion (one-loop and two-loop), beta functions, scaling relations
- **kadanoff** — Kadanoff block transformation: explicit coarse-graining with Ising recursion relations
- **universality** — Universality class taxonomy (Ising, XY, Heisenberg, agent-specific), classification, registry
- **wilson_rg** — Full Wilson RG analysis pipeline: momentum-shell integration, fixed-point extraction, universality classification

---

## Key Idea

The renormalization group answers a deep question: **why do completely different systems have identical critical exponents?**

Water at its critical point, a ferromagnet at its Curie temperature, and a binary alloy at its ordering transition all share the same critical exponents. The RG explains this: they all flow to the **same fixed point** under coarse-graining, regardless of microscopic details.

This library makes that insight computational for agent systems:

1. **Build an agent population** on a lattice with interaction couplings
2. **Coarse-grain**: merge blocks of agents into effective agents
3. **Track how couplings change** under repeated rescaling → RG flow
4. **Find fixed points** where couplings stop changing → universal behavior
5. **Classify operators** as relevant (grows), irrelevant (shrinks), or marginal (borderline)
6. **Compute critical exponents** via the epsilon expansion
7. **Classify universality**: Ising? XY? Mean-field? Agent herding?

---

## Install

```toml
[dependencies]
lau-renormalization-agents = "0.1.0"
```

Or:

```bash
cargo add lau-renormalization-agents
```

Requires Rust 2021+. Dependencies: `nalgebra` (with serde), `serde`, `serde_json`.

---

## Quick Start

### Create an agent population

```rust
use lau_renormalization_agents::{Agent, AgentPopulation};

// 8 agents on a 1D chain with coupling 1.0
let pop = AgentPopulation::chain(8, 2, 1.0);
assert_eq!(pop.len(), 8);

// 4×4 square lattice
let grid = AgentPopulation::square_lattice(4, 1, 0.5);
assert_eq!(grid.len(), 16);

// Fully-connected (mean-field)
let mf = AgentPopulation::fully_connected(10, 1, 0.3);
```

### Coarse-grain the population

```rust
use lau_renormalization_agents::{coarse_grain, CoarseGrainStrategy};

// Merge pairs of agents by averaging
let cg = coarse_grain(&pop, 2, &CoarseGrainStrategy::Mean);
assert_eq!(cg.agents.len(), 4);  // 8/2 = 4 effective agents
assert_eq!(cg.block_assignments.len(), 8);
```

### Compute RG flow

```rust
use lau_renormalization_agents::{EffectiveHamiltonian, compute_rg_flow, RGFlowConfig};

let h = EffectiveHamiltonian::ising(0.5, 0.0);
let config = RGFlowConfig { max_steps: 50, ..Default::default() };
let traj = compute_rg_flow(&h, &config);

println!("Converged: {:?}", traj.converged);
println!("Steps: {}", traj.steps.len());
```

### Find fixed points

```rust
use lau_renormalization_agents::{FixedPoint, FixedPointType};

// Gaussian fixed point (free theory)
let gaussian = FixedPoint::gaussian(3);
assert_eq!(gaussian.label, "Gaussian");

// Wilson-Fisher fixed point in d = 3 (ε = 1)
let wf = FixedPoint::wilson_fisher(1.0);
assert!(wf.couplings[0] > 0.0);

// Trivial (high/low temperature)
let ordered = FixedPoint::trivial(0.1, 2);
assert_eq!(ordered.fp_type, FixedPointType::Stable);
```

### Compute critical exponents

```rust
use lau_renormalization_agents::CriticalExponents;

// Ising (n=1) in d=3 (ε=1), one-loop
let exp = CriticalExponents::one_loop(1.0, 1);
println!("ν = {:.4}", exp.nu);      // > 0.5
println!("η = {:.4}", exp.eta);     // 0 at one-loop
println!("γ = {:.4}", exp.gamma);   // ν(2-η)

// Two-loop correction
let exp2 = CriticalExponents::two_loop(1.0, 1);
println!("η = {:.4} (nonzero at two-loop)", exp2.eta);

// Check scaling relations
assert!(exp.hyperscaling_check().abs() < 0.01);
assert!(exp.rushbrooke_check().abs() < 0.01);
```

### Classify universality

```rust
use lau_renormalization_agents::{classify_agent_system, UniversalityClass};

let result = classify_agent_system(1, 3, true, 1.0, 1);
assert_eq!(result.class, UniversalityClass::Ising);

let result2 = classify_agent_system(1, 5, true, 100.0, 1);
assert_eq!(result2.class, UniversalityClass::MeanField);  // high-dim or long-range
```

### Full Wilson RG analysis

```rust
use lau_renormalization_agents::{AgentPopulation, wilson_rg_analysis, WilsonRGConfig};

let pop = AgentPopulation::chain(16, 1, 1.0);
let analysis = wilson_rg_analysis(&pop, &WilsonRGConfig::default());

println!("Original size: {}", analysis.original_size);
println!("Universality: {:?}", analysis.universality_class);
println!("Fixed points: {}", analysis.fixed_points.len());
```

---

## API Reference

### Agent / AgentPopulation

```rust
pub struct Agent {
    pub state: DVector<f64>,        // State vector (opinion, position, etc.)
    pub couplings: DVector<f64>,    // Interaction parameters
    pub agent_type: usize,          // Type identifier
}

pub struct AgentPopulation {
    pub agents: Vec<Agent>,
    pub interaction_matrix: Vec<Vec<f64>>,  // coupling[i][j]
    pub lattice_dim: usize,         // 0 = fully connected, 1 = chain, 2 = square
    pub system_size: usize,
}
```

| Method | Description |
|--------|-------------|
| `Agent::new(state, couplings, type)` | Create agent |
| `Agent::with_state_dim(dim, type)` | Zero-initialized agent |
| `Agent::random_state(dim, rng, type)` | Random state in [−1, 1] |
| `Agent::local_energy()` | `½ s·s` |
| `Agent::interaction_energy(other, J)` | `J · s₁·s₂` |
| `AgentPopulation::fully_connected(n, dim, J)` | All-to-all coupling |
| `AgentPopulation::chain(n, dim, J)` | 1D nearest-neighbor |
| `AgentPopulation::square_lattice(L, dim, J)` | 2D square grid |
| `AgentPopulation::total_energy()` | Sum of local + interaction |
| `AgentPopulation::magnetization()` | Mean state vector |

### CoarseGrainStrategy / CoarseGrainedPopulation

```rust
pub enum CoarseGrainStrategy {
    Mean,                         // Arithmetic average
    WeightedMean(Vec<f64>),       // Weighted average
    Majority,                     // Sign of sum
    Decimation,                   // Keep first in block
    VarianceWeighted,             // Weight by inverse variance
}

pub struct CoarseGrainedPopulation {
    pub agents: Vec<Agent>,
    pub block_assignments: Vec<usize>,  // original → block
    pub retained_variance: f64,
    pub block_size: usize,
}
```

| Function | Description |
|----------|-------------|
| `coarse_grain(pop, block_size, strategy)` | Group agents into effective agents |
| `coarse_grain_interactions(matrix, blocks, n)` | Average interaction matrix |

### EffectiveHamiltonian

```rust
pub struct Coupling {
    pub name: String,
    pub value: f64,
    pub dimension: f64,    // Scaling dimension
}

pub struct EffectiveHamiltonian {
    pub couplings: Vec<Coupling>,
    pub spatial_dim: usize,
    pub field_components: usize,
}
```

| Method | Description |
|--------|-------------|
| `new(dim, n_fields)` | Minimal: mass + φ⁴ |
| `ising(J, h)` | Ising-like: `−J Σ sᵢsⱼ − h Σ sᵢ` |
| `mean_field(K, N)` | Mean-field: `−K/N (Σ sᵢ)²` |
| `evaluate(field)` | Compute `H(φ)` |
| `rescale(b)` | One RG step: `Kᵢ → Kᵢ · b^{dim_i}` |
| `beta_functions()` | `dK/dl` for each coupling |
| `add_coupling(name, val, dim)` | Add a term |
| `coupling_vector()` | Extract `DVector<f64>` |
| `set_coupling_vector(v)` | Set from vector |

### RGFlowTrajectory / RGFlowConfig

```rust
pub struct RGFlowStep {
    pub step: usize,
    pub couplings: DVector<f64>,
    pub beta: DVector<f64>,
    pub delta: DVector<f64>,
    pub scale_factor: f64,
}

pub struct RGFlowTrajectory {
    pub steps: Vec<RGFlowStep>,
    pub initial: DVector<f64>,
    pub final_couplings: Option<DVector<f64>>,
    pub converged: bool,
    pub convergence_step: Option<usize>,
}

pub struct RGFlowConfig {
    pub scale_factor: f64,   // default: 2.0
    pub max_steps: usize,    // default: 100
    pub tolerance: f64,      // default: 1e-8
    pub dt: f64,             // default: 0.01
}
```

| Function | Description |
|----------|-------------|
| `compute_rg_flow(ham, config)` | Full RG trajectory |
| `stability_matrix(ham, ε, b)` | Linearized RG (finite-difference eigenvalues) |
| `classify_eigenvalue(λ, tol)` | Relevant / Irrelevant / Marginal |
| `flow_speed(ham)` | `‖β‖` norm of beta function |

### FixedPoint

```rust
pub enum FixedPointType { Stable, Unstable, Saddle, Critical }

pub struct FixedPoint {
    pub couplings: DVector<f64>,
    pub eigenvalues: DVector<f64>,
    pub fp_type: FixedPointType,
    pub label: String,
    pub upper_critical_dim: Option<f64>,
}
```

| Method | Description |
|--------|-------------|
| `FixedPoint::gaussian(n)` | All couplings = 0, all eigenvalues = 1 |
| `FixedPoint::trivial(T, n)` | T→0 (ordered) or T→∞ (disordered) |
| `FixedPoint::wilson_fisher(ε)` | Non-trivial fixed point in d = 4 − ε |
| `FixedPoint::classify(eigenvalues, tol)` | Classify from eigenvalue spectrum |
| `n_relevant(tol)` | Count eigenvalues > 1 |
| `n_irrelevant(tol)` | Count eigenvalues < 1 |
| `basin_radius_estimate()` | `1 / max(|λ|)` |
| `find_fixed_point_iterative(K₀, R, max_iter, tol)` | Find by iterating `K' = R(K)` |

### Operator / OperatorSpectrum

```rust
pub enum Relevance {
    Relevant,                // λ > 1: grows under RG
    Irrelevant,              // λ < 1: shrinks
    Marginal,                // λ ≈ 1: borderline
    MarginallyRelevant,      // λ = 1 with log growth
    MarginallyIrrelevant,    // λ = 1 with log decay
}

pub struct Operator {
    pub name: String,
    pub eigenvalue: f64,
    pub relevance: Relevance,
    pub scaling_dimension: f64,   // y where λ = b^y
    pub breaks_symmetry: bool,
}

pub struct OperatorSpectrum {
    pub operators: Vec<Operator>,
    pub n_relevant: usize,
    pub n_irrelevant: usize,
    pub n_marginal: usize,
}
```

| Method | Description |
|--------|-------------|
| `Operator::new(name, λ, tol)` | Create and classify |
| `Operator::temperature(λ)` | Temperature operator (relevant) |
| `Operator::magnetic_field(λ)` | Magnetic field operator (breaks Z₂) |
| `Operator::phi4(λ)` | φ⁴ coupling (dimension-dependent relevance) |
| `growth_after_steps(b, n)` | Growth factor after n RG steps |
| `OperatorSpectrum::from_eigenvalues(λs, names, tol)` | Build full spectrum |
| `relevant_operators()` | Filter to relevant |
| `irrelevant_operators()` | Filter to irrelevant |
| `critical_codimension()` | Number of relevant operators |

### CriticalExponents (Epsilon Expansion)

```rust
pub struct CriticalExponents {
    pub nu: f64,       // Correlation length: ξ ~ |t|^{−ν}
    pub eta: f64,      // Anomalous dimension: G ~ r^{−(d−2+η)}
    pub gamma: f64,    // Susceptibility: χ ~ |t|^{−γ}
    pub alpha: f64,    // Specific heat: C ~ |t|^{−α}
    pub beta_m: f64,   // Magnetization: M ~ (−t)^{β}
    pub delta: f64,    // Critical isotherm: M ~ h^{1/δ}
    pub epsilon: f64,
    pub n_components: usize,
    pub order: usize,  // 1 = one-loop, 2 = two-loop
}
```

| Method | Description |
|--------|-------------|
| `one_loop(ε, n)` | One-loop ε-expansion |
| `two_loop(ε, n)` | Two-loop with η correction |
| `hyperscaling_check()` | `2 − α − dν` (should ≈ 0) |
| `rushbrooke_check()` | `α + 2β + γ − 2` (should ≈ 0) |
| `widom_check()` | `γ − β(δ−1)` (should ≈ 0) |
| `fisher_check()` | `γ − ν(2−η)` (should ≈ 0) |

| Function | Description |
|----------|-------------|
| `beta_phi4(g, ε, n, order)` | β-function for φ⁴ theory |
| `fixed_point_coupling(ε, n, order)` | g* from ε-expansion |
| `compute_eta(ε, n)` | Anomalous dimension η |

### Kadanoff Step / Full Transformation

```rust
pub struct KadanoffConfig {
    pub block_factor: usize,          // default: 2
    pub strategy: CoarseGrainStrategy,
    pub rescale_couplings: bool,
    pub temperature: f64,
}

pub struct KadanoffStep {
    pub n_before: usize,
    pub n_after: usize,
    pub block_factor: usize,
    pub effective_hamiltonian: EffectiveHamiltonian,
    pub coupling_ratio: f64,
}
```

| Function | Description |
|----------|-------------|
| `kadanoff_step(pop, config)` | One block transformation |
| `kadanoff_full(pop, config, max_steps)` | Repeated until convergence |
| `ising_recursion(K, b, dim)` | Exact/approximate Ising RG recursion |
| `find_critical_coupling(b, dim, tol)` | Binary search for K* where K' = K |

### UniversalityClass / ClassificationResult

```rust
pub enum UniversalityClass {
    MeanField,           // d ≥ 4
    Ising,               // n = 1, Z₂ symmetry
    XY,                  // n = 2, O(2) symmetry
    Heisenberg,          // n = 3, O(3) symmetry
    On(usize),           // O(n) general
    Percolation,         // Upper critical dim = 6
    AgentHerding,        // Agent clustering
    AgentFlocking,       // Agent alignment
    AgentConsensus,      // Opinion convergence
    Custom { name, n_components, symmetry_group },
}

pub struct ClassificationResult {
    pub class: UniversalityClass,
    pub confidence: f64,           // 0–1
    pub matching_criteria: Vec<String>,
    pub effective_dimension: f64,
    pub order_parameter_dim: usize,
}

pub struct UniversalityRegistry {
    pub classes: Vec<(UniversalityClass, CriticalExponents)>,
}
```

| Method / Function | Description |
|-------------------|-------------|
| `UniversalityClass::n_components()` | Order parameter dimension |
| `UniversalityClass::critical_exponents(d)` | ε-expansion exponents |
| `UniversalityClass::upper_critical_dimension()` | d_c (4 or 6) |
| `UniversalityClass::lower_critical_dimension()` | d_l |
| `classify_agent_system(...)` | Classify from system parameters |
| `same_universality_class(fp1, fp2, tol)` | Compare fixed points |
| `UniversalityRegistry::standard(d)` | Standard classes registry |
| `registry.find_match(ν, η, tol)` | Match by critical exponents |

### WilsonRGAnalysis / WilsonRGConfig

```rust
pub struct WilsonRGAnalysis {
    pub original_size: usize,
    pub spatial_dim: usize,
    pub flow: RGFlowTrajectory,
    pub fixed_points: Vec<FixedPoint>,
    pub operator_spectrum: Option<OperatorSpectrum>,
    pub universality_class: Option<UniversalityClass>,
    pub n_steps: usize,
    pub final_effective_agents: usize,
}

pub struct WilsonRGConfig {
    pub flow_config: RGFlowConfig,
    pub kadanoff_config: KadanoffConfig,
    pub n_components: usize,   // default: 1
    pub classify: bool,        // default: true
}
```

| Function | Description |
|----------|-------------|
| `wilson_rg_analysis(pop, config)` | Full analysis pipeline |
| `build_effective_hamiltonian(pop)` | From average coupling |
| `extract_fixed_points(flow)` | From RG trajectory |
| `momentum_shell_rg(g, m, b, d, n)` | One-loop momentum-shell step |
| `momentum_shell_rg_flow(g, m, b, d, n, steps)` | Multi-step trajectory |

---

## How It Works

1. **Model agents**: Each agent has a state vector `sᵢ` (opinion, position, energy) and coupling parameters. Populations live on lattices (chain, square, fully-connected).

2. **Coarse-grain**: Group agents into blocks and replace each block with a single effective agent. Five strategies: mean, weighted mean, majority vote, decimation, variance-weighted.

3. **Effective Hamiltonian**: `H_eff = Σ Kᵢ Oᵢ(φ)` where `Kᵢ` are coupling constants and `Oᵢ` are operators (mass, φ⁴, φ⁶, external field). Under rescaling, `Kᵢ → Kᵢ · b^{dim(Kᵢ)}`.

4. **RG flow**: Repeatedly rescale and track how couplings evolve. The trajectory in coupling space is the RG flow. It converges to fixed points.

5. **Fixed points**: `K*` where `R(K*) = K*`. Classified by eigenvalues of the linearized transformation: Stable (all |λ| < 1), Unstable (all |λ| > 1), Saddle (mixed), Critical (at a phase transition).

6. **Operators**: Near a fixed point, perturbations `δKᵢ` evolve as `δKᵢ' = λᵢ δKᵢ`. Relevant operators (λ > 1) grow and change macro behavior. Irrelevant operators (λ < 1) die out.

7. **Epsilon expansion**: Compute critical exponents as power series in ε = 4 − d. One-loop: η = 0, ν = ½ + (n+2)ε/(4(n+8)). Two-loop adds η correction.

8. **Kadanoff blocks**: Explicit coarse-graining via the Kadanoff procedure with Ising recursion relations (`tanh K' = (tanh K)^b` in 1D).

9. **Universality**: Systems flowing to the same fixed point share critical exponents regardless of microscopic details. The library classifies agent systems into known universality classes.

---

## The Math

### The Renormalization Group

The **renormalization group (RG)** is a mathematical framework for understanding how physical systems behave at different length scales. The key operation is **coarse-graining**: integrate out short-distance degrees of freedom and rescale.

The RG transformation `R_b` maps coupling constants:

```
K' = R_b(K)
```

where `b > 1` is the rescaling factor. Iterating gives the **RG flow**:

```
K → R_b(K) → R_b²(K) → ...
```

### Coarse-Graining and Block Spins

**Kadanoff's block spin transformation** is the most intuitive RG procedure:

1. Divide the lattice into blocks of `b^d` sites
2. Replace each block with a single effective spin (block spin)
3. Rescale lengths: `x' = x/b`
4. Compute the effective Hamiltonian for block spins

For a 1D Ising chain with coupling `K`, decimation gives:

```
tanh(K') = (tanh K)^b
```

This always flows to `K = 0` (disordered) — confirming there's no phase transition in 1D.

### Effective Hamiltonians and Coupling Flow

The effective Hamiltonian is:

```
H_eff = Σᵢ Kᵢ Oᵢ(φ)
```

where `Kᵢ` are coupling constants and `Oᵢ` are operators (φ², φ⁴, φ⁶, ...). Under rescaling by factor `b`:

```
Kᵢ → Kᵢ' = Kᵢ · b^{yᵢ}
```

where `yᵢ` is the **scaling dimension** of operator `Oᵢ`. The **beta function** describes the flow:

```
βᵢ = dKᵢ/dl = yᵢ Kᵢ
```

where `l = ln(b)` is the RG "time."

### Fixed Points and Criticality

A **fixed point** `K*` satisfies `R_b(K*) = K*`. Classification:

- **Stable (sink)**: all eigenvalues |λ| < 1. Nearby flows converge. Corresponds to trivial phases (T = 0 or T = ∞).
- **Unstable (source)**: all eigenvalues |λ| > 1. Nearby flows diverge. Rare in practice.
- **Saddle (critical)**: mixed eigenvalues. The **critical surface** (manifold of flows into the saddle) has codimension = number of relevant operators.
- **Gaussian**: all couplings = 0 (free theory). Stable above the upper critical dimension.
- **Wilson-Fisher**: non-trivial fixed point accessible via ε-expansion. Controls critical behavior in d = 2, 3.

### Relevant, Irrelevant, and Marginal Operators

Near a fixed point, perturbations evolve as:

```
δKᵢ' = λᵢ δKᵢ
```

- **Relevant** (`λ > 1`): grows under RG. These operators change macro behavior. The number of relevant operators = codimension of the critical surface = number of parameters you need to tune to reach criticality.
- **Irrelevant** (`λ < 1`): shrinks. Microscopic details that wash out at large scales.
- **Marginal** (`λ = 1`): neither grows nor shrinks. Requires higher-order analysis. Can be marginally relevant (grows logarithmically) or marginally irrelevant (decays logarithmically).

For the Ising model, the two relevant operators are:
1. **Temperature** `t = (T − Tc)/Tc` — tunes across the phase transition
2. **Magnetic field** `h` — breaks the Z₂ symmetry

### Epsilon Expansion and Critical Exponents

The **epsilon expansion** computes critical exponents as power series in `ε = d_c − d` where `d_c = 4` is the upper critical dimension for φ⁴ theory.

**One-loop** results:

```
g* = ε · 8π²/(n+8)       (Wilson-Fisher fixed point)
η = 0                      (first non-trivial contribution at two loops)
ν = 1/2 + (n+2)ε/(4(n+8))
γ = ν(2 − η)
α = 2 − dν
β = ν(d − 2 + η)/2
δ = (d + 2 − η)/(d − 2 + η)
```

**Two-loop** adds:

```
η = (n+2)ε²/(2(n+8)²)
ν = 1/2 + (n+2)ε/(4(n+8)) + (n+2)(n+4)ε²/(8(n+8)²)
```

**Scaling relations** (exact, all orders):
- **Hyperscaling**: `2 − α = dν`
- **Rushbrooke**: `α + 2β + γ = 2`
- **Widom**: `γ = β(δ − 1)`
- **Fisher**: `γ = ν(2 − η)`

### Kadanoff Block Transformation

The Kadanoff procedure gives an explicit RG transformation:

1. **Block**: group sites into `b^d` blocks
2. **Average**: compute block spin via chosen strategy (mean, decimation, etc.)
3. **Rescale**: compute effective coupling `K'` from the block Hamiltonian
4. **Recurse**: repeat until the system is a single site

For the **1D Ising model** with decimation (`b = 2`):

```
K' = atanh(tanh(K)²)
```

This always gives `K' < K`, confirming no phase transition in 1D.

For **2D** (Migdal-Kadanoff approximation):

```
K' = b^(d−1) · K
```

The **critical coupling** is found by binary search: the value `K*` where `K' = K`.

### Wilson's Momentum-Shell RG

Wilson's approach integrates out high-momentum modes shell by shell:

1. Start with Hamiltonian in momentum space with cutoff Λ
2. Integrate modes with `Λ/b < |k| < Λ`
3. Rescale momenta: `k' = bk` to restore the cutoff
4. The couplings change due to the integrated modes

At **one loop**, the corrections are:

```
δm² = (n+2) · g · V_shell / 2
δg = −(n+8) · g² · V_shell / 2
```

where `V_shell = 1 − b^{−d}` is the shell volume fraction.

After rescaling:

```
m'² = b²(m² + δm²)
g' = b^{4−d}(g + δg)
```

In `d < 4`, the coupling `g` grows (relevant). At the fixed point `g*`, the flow balances the growth against the loop correction.

### Universality Classes

Systems in the same universality class share:

1. **Same fixed point** of the RG flow
2. **Same critical exponents** (ν, η, γ, α, β, δ)
3. **Same scaling functions**

Standard classes:

| Class | Symmetry | n | d_c | Example |
|-------|----------|---|-----|---------|
| Mean Field | — | any | 4+ | Long-range interactions |
| Ising | Z₂ | 1 | 4 | Liquid-gas, binary alloy |
| XY | O(2) | 2 | 4 | Superfluid, superconductor |
| Heisenberg | O(3) | 3 | 4 | Ferromagnet |
| Percolation | — | — | 6 | Random networks |

Agent-specific classes:

| Class | Behavior | n | Example |
|-------|----------|---|---------|
| AgentHerding | Clustering | 1 | Market panics |
| AgentFlocking | Alignment | 2 | Bird flocks, traffic |
| AgentConsensus | Convergence | 1 | Opinion dynamics |

### Agent Systems as Statistical Mechanics

The key insight of this library: **agent systems are statistical mechanical systems**. The mapping is:

| Physics | Agents |
|---------|--------|
| Spin `sᵢ` | Agent state (opinion, position) |
| Coupling `J` | Interaction strength |
| Temperature `T` | Noise / exploration rate |
| Magnetization `M` | Consensus / order parameter |
| Phase transition | Collective behavior change |
| Fixed point | Universal dynamics class |

The RG then tells you: **which microscopic details matter** (relevant operators) and **which don't** (irrelevant operators). This is the deepest insight of renormalization — most details wash out at large scales.

---

## License

MIT
