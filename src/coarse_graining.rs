//! Coarse-graining: merge groups of agents into single effective agents.
//!
//! This is the core operation of RG — zooming out by averaging or
//! decimating agent degrees of freedom.

use crate::agent::{Agent, AgentPopulation};
use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// Strategy for merging agent groups.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum CoarseGrainStrategy {
    /// Simple arithmetic mean of states.
    Mean,
    /// Weighted mean with given weights per agent.
    WeightedMean(Vec<f64>),
    /// Majority vote (for discrete states, rounded).
    Majority,
    /// Decimation: keep only the first agent in each block.
    Decimation,
    /// Variance-weighted: weight by inverse variance.
    VarianceWeighted,
}

/// Result of coarse-graining a population.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoarseGrainedPopulation {
    /// The effective agents after coarse-graining.
    pub agents: Vec<Agent>,
    /// Block assignment: original_agent_index -> block_index.
    pub block_assignments: Vec<usize>,
    /// Variance retained at each step.
    pub retained_variance: f64,
    /// Number of original agents per block.
    pub block_size: usize,
}

/// Coarse-grain a population by grouping agents into blocks.
pub fn coarse_grain(population: &AgentPopulation, block_size: usize, strategy: &CoarseGrainStrategy) -> CoarseGrainedPopulation {
    let n = population.agents.len();
    let n_blocks = (n + block_size - 1) / block_size;
    let state_dim = if n > 0 { population.agents[0].state.len() } else { 0 };

    let mut block_agents = Vec::with_capacity(n_blocks);
    let mut assignments = vec![0usize; n];
    let mut total_var = 0.0;

    for b in 0..n_blocks {
        let start = b * block_size;
        let end = ((b + 1) * block_size).min(n);
        let members: Vec<usize> = (start..end).collect();
        for &m in &members { assignments[m] = b; }

        let effective_state = match strategy {
            CoarseGrainStrategy::Mean => {
                let mut sum = DVector::zeros(state_dim);
                for &m in &members { sum += &population.agents[m].state; }
                sum / members.len() as f64
            }
            CoarseGrainStrategy::WeightedMean(weights) => {
                let mut sum = DVector::zeros(state_dim);
                let mut w_total = 0.0;
                for &m in &members {
                    let w = weights.get(m).copied().unwrap_or(1.0);
                    sum += &population.agents[m].state * w;
                    w_total += w;
                }
                if w_total > 0.0 { sum / w_total } else { sum }
            }
            CoarseGrainStrategy::Majority => {
                let mut sum = DVector::zeros(state_dim);
                for &m in &members { sum += &population.agents[m].state; }
                sum.map(|x| if x >= 0.0 { 1.0 } else { -1.0 })
            }
            CoarseGrainStrategy::Decimation => {
                population.agents[start].state.clone()
            }
            CoarseGrainStrategy::VarianceWeighted => {
                let mean: DVector<f64> = {
                    let mut s = DVector::zeros(state_dim);
                    for &m in &members { s += &population.agents[m].state; }
                    s / members.len() as f64
                };
                let mut var = DVector::zeros(state_dim);
                for &m in &members {
                    let diff = &population.agents[m].state - &mean;
                    var += &diff.component_mul(&diff);
                }
                total_var += var.sum();
                let weights: DVector<f64> = var.map(|v| if v > 1e-10 { 1.0 / v } else { 1.0 });
                let mut sum = DVector::zeros(state_dim);
                let mut w_total = 0.0;
                for &m in &members {
                    let w: f64 = (&population.agents[m].state - &mean).component_mul(&weights).sum().abs();
                    sum += &population.agents[m].state * w;
                    w_total += w;
                }
                if w_total > 0.0 { sum / w_total } else { mean }
            }
        };

        // Effective couplings: average of member couplings
        let mut eff_couplings = DVector::zeros(state_dim);
        for &m in &members { eff_couplings += &population.agents[m].couplings; }
        eff_couplings /= members.len() as f64;

        block_agents.push(Agent::new(effective_state, eff_couplings, b));
    }

    // Estimate retained variance
    let retained = if total_var > 0.0 { 1.0 - total_var / (n as f64 * state_dim as f64).max(1.0) } else { 1.0 };

    CoarseGrainedPopulation {
        agents: block_agents,
        block_assignments: assignments,
        retained_variance: retained,
        block_size,
    }
}

/// Build a coarse-grained interaction matrix from original.
pub fn coarse_grain_interactions(
    interaction_matrix: &[Vec<f64>],
    block_assignments: &[usize],
    n_blocks: usize,
) -> Vec<Vec<f64>> {
    let mut new_im = vec![vec![0.0; n_blocks]; n_blocks];
    let mut counts = vec![vec![0usize; n_blocks]; n_blocks];
    for (i, row) in interaction_matrix.iter().enumerate() {
        for (j, &c) in row.iter().enumerate() {
            let bi = block_assignments[i];
            let bj = block_assignments[j];
            new_im[bi][bj] += c;
            counts[bi][bj] += 1;
        }
    }
    for i in 0..n_blocks {
        for j in 0..n_blocks {
            if counts[i][j] > 0 { new_im[i][j] /= counts[i][j] as f64; }
        }
    }
    new_im
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pop() -> AgentPopulation {
        AgentPopulation::fully_connected(8, 2, 1.0)
    }

    #[test]
    fn test_mean_coarse_grain() {
        let pop = make_pop();
        let result = coarse_grain(&pop, 2, &CoarseGrainStrategy::Mean);
        assert_eq!(result.agents.len(), 4);
        assert_eq!(result.block_assignments.len(), 8);
    }

    #[test]
    fn test_weighted_mean_coarse_grain() {
        let pop = make_pop();
        let weights = vec![1.0; 8];
        let result = coarse_grain(&pop, 4, &CoarseGrainStrategy::WeightedMean(weights));
        assert_eq!(result.agents.len(), 2);
    }

    #[test]
    fn test_majority_coarse_grain() {
        let mut pop = make_pop();
        pop.agents[0].state[0] = 1.0;
        pop.agents[1].state[0] = 1.0;
        pop.agents[2].state[0] = -1.0;
        pop.agents[3].state[0] = -1.0;
        let result = coarse_grain(&pop, 4, &CoarseGrainStrategy::Majority);
        assert_eq!(result.agents.len(), 2);
        // First block: +1 +1 -1 -1 -> sum=0 -> rounds to 1.0 (>=0)
        assert!(result.agents[0].state[0] >= 0.0);
    }

    #[test]
    fn test_decimation_coarse_grain() {
        let pop = make_pop();
        let result = coarse_grain(&pop, 2, &CoarseGrainStrategy::Decimation);
        assert_eq!(result.agents.len(), 4);
    }

    #[test]
    fn test_variance_weighted_coarse_grain() {
        let pop = make_pop();
        let result = coarse_grain(&pop, 2, &CoarseGrainStrategy::VarianceWeighted);
        assert_eq!(result.agents.len(), 4);
    }

    #[test]
    fn test_coarse_grain_interactions() {
        let pop = make_pop();
        let result = coarse_grain(&pop, 2, &CoarseGrainStrategy::Mean);
        let new_im = coarse_grain_interactions(&pop.interaction_matrix, &result.block_assignments, result.agents.len());
        assert_eq!(new_im.len(), 4);
        assert_eq!(new_im[0].len(), 4);
    }

    #[test]
    fn test_uneven_blocks() {
        let pop = AgentPopulation::fully_connected(7, 1, 0.5);
        let result = coarse_grain(&pop, 3, &CoarseGrainStrategy::Mean);
        assert_eq!(result.agents.len(), 3); // ceil(7/3) = 3
    }

    #[test]
    fn test_retained_variance_range() {
        let pop = make_pop();
        let result = coarse_grain(&pop, 2, &CoarseGrainStrategy::Mean);
        assert!(result.retained_variance <= 1.0);
    }

    #[test]
    fn test_single_agent_blocks() {
        let pop = AgentPopulation::fully_connected(4, 1, 0.5);
        let result = coarse_grain(&pop, 1, &CoarseGrainStrategy::Mean);
        assert_eq!(result.agents.len(), 4);
    }

    #[test]
    fn test_full_block() {
        let pop = AgentPopulation::fully_connected(4, 1, 0.5);
        let result = coarse_grain(&pop, 4, &CoarseGrainStrategy::Mean);
        assert_eq!(result.agents.len(), 1);
    }
}
