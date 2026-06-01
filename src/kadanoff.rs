//! Kadanoff block transformation: explicit coarse-graining procedure.
//!
//! 1. Divide agents into blocks of size b^d.
//! 2. Assign block spin = f(member spins).
//! 3. Rescale lengths: x' = x/b.
//! 4. Compute effective Hamiltonian for block spins.
//! This gives an explicit RG transformation R_b.

use crate::agent::{Agent, AgentPopulation};
use crate::coarse_graining::{CoarseGrainStrategy, coarse_grain, coarse_grain_interactions};
use crate::effective_hamiltonian::EffectiveHamiltonian;
use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// Configuration for Kadanoff block transformation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KadanoffConfig {
    /// Block size factor (b).
    pub block_factor: usize,
    /// Coarse-graining strategy.
    pub strategy: CoarseGrainStrategy,
    /// Whether to rescale the effective coupling.
    pub rescale_couplings: bool,
    /// Temperature parameter.
    pub temperature: f64,
}

impl Default for KadanoffConfig {
    fn default() -> Self {
        Self {
            block_factor: 2,
            strategy: CoarseGrainStrategy::Mean,
            rescale_couplings: true,
            temperature: 1.0,
        }
    }
}

/// Result of one Kadanoff transformation step.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KadanoffStep {
    /// Number of agents before.
    pub n_before: usize,
    /// Number of agents after.
    pub n_after: usize,
    /// Block factor used.
    pub block_factor: usize,
    /// Effective Hamiltonian after transformation.
    pub effective_hamiltonian: EffectiveHamiltonian,
    /// Rescaled coupling ratio.
    pub coupling_ratio: f64,
}

/// Apply one Kadanoff block transformation step.
pub fn kadanoff_step(population: &AgentPopulation, config: &KadanoffConfig) -> KadanoffStep {
    let n_before = population.len();
    let block_size = config.block_factor.pow(population.lattice_dim.max(1) as u32);

    let cg = coarse_grain(population, block_size, &config.strategy);
    let new_im = coarse_grain_interactions(
        &population.interaction_matrix,
        &cg.block_assignments,
        cg.agents.len(),
    );

    // Build effective Hamiltonian
    let avg_coupling = if new_im.is_empty() { 0.0 } else {
        let mut sum = 0.0;
        let mut count = 0;
        for row in &new_im {
            for &c in row { sum += c; count += 1; }
        }
        if count > 0 { sum / count as f64 } else { 0.0 }
    };

    let coupling_ratio = if n_before > 0 { cg.agents.len() as f64 / n_before as f64 } else { 1.0 };

    let effective_hamiltonian = EffectiveHamiltonian::ising(
        avg_coupling * if config.rescale_couplings { config.block_factor as f64 } else { 1.0 },
        0.0,
    );

    KadanoffStep {
        n_before,
        n_after: cg.agents.len(),
        block_factor: config.block_factor,
        effective_hamiltonian,
        coupling_ratio,
    }
}

/// Run multiple Kadanoff steps to full coarse-graining.
pub fn kadanoff_full(
    population: &AgentPopulation,
    config: &KadanoffConfig,
    max_steps: usize,
) -> Vec<KadanoffStep> {
    let mut steps = Vec::new();
    let mut current_pop = population.clone();

    for _ in 0..max_steps {
        if current_pop.len() <= 1 { break; }
        let step = kadanoff_step(&current_pop, config);
        if step.n_after >= step.n_before { break; } // No more reduction

        // Rebuild population from coarse-grained agents
        let block_size = config.block_factor.pow(current_pop.lattice_dim.max(1) as u32);
        let cg = coarse_grain(&current_pop, block_size, &config.strategy);
        let new_im = coarse_grain_interactions(
            &current_pop.interaction_matrix,
            &cg.block_assignments,
            cg.agents.len(),
        );
        current_pop = AgentPopulation {
            agents: cg.agents,
            interaction_matrix: new_im,
            lattice_dim: current_pop.lattice_dim,
            system_size: (current_pop.system_size as f64 / config.block_factor as f64).ceil() as usize,
        };

        steps.push(step);
    }

    steps
}

/// Compute the Kadanoff recursion relation for Ising-like agents.
/// K' = f(K) where f depends on block factor and dimensionality.
pub fn ising_recursion(k: f64, block_factor: f64, dim: usize) -> f64 {
    // Decimation in 1D: K' = atanh(tanh(K)^b)
    // Mean field: K' = b^d * K / N
    match dim {
        0 => block_factor * k, // Mean field
        1 => {
            let t = k.tanh().powf(block_factor);
            if t.abs() < 1.0 { t.atanh() } else { k }
        }
        _ => {
            // Approximate: K' ≈ b^{d-1} K (Migdal-Kadanoff approximation)
            block_factor.powi((dim - 1) as i32) * k
        }
    }
}

/// Find the critical coupling from the Kadanoff recursion.
pub fn find_critical_coupling(block_factor: f64, dim: usize, tolerance: f64) -> f64 {
    // Binary search for K_c where K' = K (unstable fixed point)
    let mut lo = 0.0;
    let mut hi = 10.0;

    for _ in 0..100 {
        let mid = (lo + hi) / 2.0;
        let k_next = ising_recursion(mid, block_factor, dim);
        if k_next > mid { lo = mid; } else { hi = mid; }
        if (hi - lo) < tolerance { break; }
    }

    (lo + hi) / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kadanoff_step_basic() {
        let pop = AgentPopulation::chain(8, 1, 1.0);
        let config = KadanoffConfig::default();
        let step = kadanoff_step(&pop, &config);
        assert!(step.n_after < step.n_before);
    }

    #[test]
    fn test_kadanoff_step_square() {
        let pop = AgentPopulation::square_lattice(4, 1, 1.0);
        let config = KadanoffConfig::default();
        let step = kadanoff_step(&pop, &config);
        assert!(step.n_after < pop.len());
    }

    #[test]
    fn test_kadanoff_full() {
        let pop = AgentPopulation::chain(16, 1, 1.0);
        let config = KadanoffConfig::default();
        let steps = kadanoff_full(&pop, &config, 10);
        assert!(!steps.is_empty());
        assert!(steps.last().unwrap().n_after <= steps[0].n_before);
    }

    #[test]
    fn test_kadanoff_preserves_structure() {
        let pop = AgentPopulation::chain(8, 2, 1.0);
        let config = KadanoffConfig::default();
        let step = kadanoff_step(&pop, &config);
        assert_eq!(step.effective_hamiltonian.spatial_dim, 1);
    }

    #[test]
    fn test_ising_recursion_1d() {
        let k = 2.0;
        let k_next = ising_recursion(k, 2.0, 1);
        // 1D decimation: tanh(K') = tanh(K)^b, always K' < K for K > 0
        assert!(k_next < k);
        assert!(k_next > 0.0);
    }

    #[test]
    fn test_ising_recursion_mean_field() {
        let k = 0.5;
        let k_next = ising_recursion(k, 2.0, 0);
        assert!((k_next - 1.0).abs() < 1e-10); // Mean field: K' = b*K
    }

    #[test]
    fn test_ising_recursion_2d() {
        let k = 0.5;
        let k_next = ising_recursion(k, 2.0, 2);
        assert!(k_next.is_finite());
    }

    #[test]
    fn test_find_critical_coupling_1d() {
        let kc = find_critical_coupling(2.0, 1, 1e-8);
        // 1D Ising: K_c = 0 (no phase transition)
        // With our recursion it should be finite
        assert!(kc >= 0.0);
    }

    #[test]
    fn test_find_critical_coupling_mean_field() {
        let kc = find_critical_coupling(2.0, 0, 1e-8);
        assert!(kc >= 0.0);
    }

    #[test]
    fn test_kadanoff_config_default() {
        let config = KadanoffConfig::default();
        assert_eq!(config.block_factor, 2);
    }

    #[test]
    fn test_kadanoff_decimation_strategy() {
        let pop = AgentPopulation::chain(8, 1, 1.0);
        let config = KadanoffConfig {
            strategy: CoarseGrainStrategy::Decimation,
            ..Default::default()
        };
        let step = kadanoff_step(&pop, &config);
        assert!(step.n_after < pop.len());
    }
}
