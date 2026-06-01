# lau-renormalization-agents

Wilson's renormalization group applied to agent systems — coarse-graining agent behavior reveals universal structure.

When you zoom out from individual agent decisions, you see collective behavior. The renormalization group tracks how agent dynamics change under coarse-graining. Fixed points of RG flow = universal agent behavior classes.

## Core Concepts

- **Wilson RG**: Block spin transformation for agent populations
- **Coarse-graining**: Merge groups of agents into single effective agents
- **Effective Hamiltonian**: How agent dynamics change under coarse-graining
- **RG Flow**: Trajectory in parameter space as you zoom out
- **Fixed Points**: Stable (attractors) and unstable (critical) fixed points of RG flow
- **Critical Exponents**: Universal numbers that characterize fixed points
- **Universality Classes**: Agents with different micro-dynamics but same RG fixed point = same macro behavior
- **Relevant/Irrelevant/Marginal Operators**: Which perturbations change behavior vs don't matter
- **Epsilon Expansion**: Perturbative RG near critical dimension
- **Kadanoff Block Transformation**: Explicit coarse-graining procedure

## Usage

```rust
use lau_renormalization_agents::*;

// Create a population of agents
let pop = AgentPopulation::chain(100, 1, 1.0);

// Run Wilson RG analysis
let config = WilsonRGConfig::default();
let analysis = wilson_rg_analysis(&pop, &config);

// Classify into universality class
let result = classify_agent_system(1, 3, true, 1.0, 1);
println!("Universality class: {}", result.class);

// Compute critical exponents via epsilon expansion
let exponents = CriticalExponents::one_loop(1.0, 1); // ε=1, n=1 (Ising)
println!("ν = {}", exponents.nu);
println!("η = {}", exponents.eta);
```

## Key Insight

Only a few universality classes of collective agent behavior exist, just like in statistical physics. Different micro-level agent rules can produce identical macro-level behavior if they flow to the same RG fixed point.
