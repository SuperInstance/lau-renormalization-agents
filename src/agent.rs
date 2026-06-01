//! Agent model: individual agents with state, parameters, and interaction rules.

use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// Single agent with state vector and parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Agent {
    /// State vector (e.g., opinion, position, energy level).
    pub state: DVector<f64>,
    /// Coupling parameters governing interactions.
    pub couplings: DVector<f64>,
    /// Agent type identifier (for heterogeneous populations).
    pub agent_type: usize,
}

impl Agent {
    /// Create a new agent with given state and couplings.
    pub fn new(state: DVector<f64>, couplings: DVector<f64>, agent_type: usize) -> Self {
        Self { state, couplings, agent_type }
    }

    /// Create a uniform agent with zero couplings.
    pub fn with_state_dim(dim: usize, agent_type: usize) -> Self {
        Self {
            state: DVector::zeros(dim),
            couplings: DVector::zeros(dim),
            agent_type,
        }
    }

    /// Random state in [-1, 1] per dimension (seeded externally).
    pub fn random_state(dim: usize, rng: &mut impl FnMut() -> f64, agent_type: usize) -> Self {
        let mut data = vec![0.0; dim];
        for x in &mut data { *x = 2.0 * rng() - 1.0; }
        let state = DVector::from_vec(data);
        let couplings = DVector::zeros(dim);
        Self { state, couplings, agent_type }
    }

    /// Compute energy (Hamiltonian) contribution of this agent.
    pub fn local_energy(&self) -> f64 {
        0.5 * self.state.dot(&self.state)
    }

    /// Interaction energy with another agent given coupling strength.
    pub fn interaction_energy(&self, other: &Agent, coupling: f64) -> f64 {
        coupling * self.state.dot(&other.state)
    }
}

/// A population of agents on a lattice or graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentPopulation {
    /// Agents in the population.
    pub agents: Vec<Agent>,
    /// Interaction matrix: coupling[i][j] = strength of i↔j interaction.
    pub interaction_matrix: Vec<Vec<f64>>,
    /// Lattice dimension (0 = mean-field / fully connected).
    pub lattice_dim: usize,
    /// Linear system size L (total agents = L^d for d > 0).
    pub system_size: usize,
}

impl AgentPopulation {
    /// Create a fully-connected population with uniform coupling.
    pub fn fully_connected(n: usize, state_dim: usize, coupling: f64) -> Self {
        let agents = (0..n).map(|i| Agent::with_state_dim(state_dim, i % 2)).collect();
        let interaction_matrix = vec![vec![coupling; n]; n];
        Self { agents, interaction_matrix, lattice_dim: 0, system_size: n }
    }

    /// Create a 1D chain of agents.
    pub fn chain(n: usize, state_dim: usize, coupling: f64) -> Self {
        let agents = (0..n).map(|i| Agent::with_state_dim(state_dim, i % 2)).collect();
        let mut im = vec![vec![0.0; n]; n];
        for i in 0..n {
            if i > 0 { im[i][i - 1] = coupling; }
            if i + 1 < n { im[i][i + 1] = coupling; }
        }
        Self { agents, interaction_matrix: im, lattice_dim: 1, system_size: n }
    }

    /// Create a 2D square lattice.
    pub fn square_lattice(l: usize, state_dim: usize, coupling: f64) -> Self {
        let n = l * l;
        let agents = (0..n).map(|i| Agent::with_state_dim(state_dim, i % 3)).collect();
        let mut im = vec![vec![0.0; n]; n];
        for i in 0..l {
            for j in 0..l {
                let idx = i * l + j;
                if i + 1 < l { let idx2 = (i + 1) * l + j; im[idx][idx2] = coupling; im[idx2][idx] = coupling; }
                if j + 1 < l { let idx2 = i * l + (j + 1); im[idx][idx2] = coupling; im[idx2][idx] = coupling; }
            }
        }
        Self { agents, interaction_matrix: im, lattice_dim: 2, system_size: l }
    }

    /// Total energy of the population.
    pub fn total_energy(&self) -> f64 {
        let mut e = 0.0;
        for a in &self.agents { e += a.local_energy(); }
        for i in 0..self.agents.len() {
            for j in i + 1..self.agents.len() {
                e += self.agents[i].interaction_energy(&self.agents[j], self.interaction_matrix[i][j]);
            }
        }
        e
    }

    /// Magnetization (mean state vector).
    pub fn magnetization(&self) -> DVector<f64> {
        if self.agents.is_empty() { return DVector::zeros(0); }
        let dim = self.agents[0].state.len();
        let mut mag = DVector::zeros(dim);
        for a in &self.agents { mag += &a.state; }
        mag /= self.agents.len() as f64;
        mag
    }

    /// Number of agents.
    pub fn len(&self) -> usize { self.agents.len() }
    pub fn is_empty(&self) -> bool { self.agents.is_empty() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::dmatrix;

    #[test]
    fn test_agent_creation() {
        let a = Agent::new(DVector::from_vec(vec![1.0, 2.0]), DVector::from_vec(vec![0.5]), 0);
        assert_eq!(a.state.len(), 2);
        assert_eq!(a.agent_type, 0);
    }

    #[test]
    fn test_agent_with_state_dim() {
        let a = Agent::with_state_dim(3, 1);
        assert_eq!(a.state.len(), 3);
        assert_eq!(a.couplings.len(), 3);
    }

    #[test]
    fn test_agent_local_energy() {
        let a = Agent::new(DVector::from_vec(vec![3.0, 4.0]), DVector::zeros(2), 0);
        assert!((a.local_energy() - 12.5).abs() < 1e-10);
    }

    #[test]
    fn test_interaction_energy() {
        let a1 = Agent::new(DVector::from_vec(vec![1.0]), DVector::zeros(1), 0);
        let a2 = Agent::new(DVector::from_vec(vec![1.0]), DVector::zeros(1), 0);
        assert!((a1.interaction_energy(&a2, 0.5) - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_fully_connected_population() {
        let pop = AgentPopulation::fully_connected(5, 2, 0.3);
        assert_eq!(pop.len(), 5);
        assert_eq!(pop.lattice_dim, 0);
    }

    #[test]
    fn test_chain_population() {
        let pop = AgentPopulation::chain(4, 1, 1.0);
        assert_eq!(pop.len(), 4);
        assert!(pop.interaction_matrix[0][1] > 0.0);
        assert_eq!(pop.interaction_matrix[0][3], 0.0);
    }

    #[test]
    fn test_square_lattice_population() {
        let pop = AgentPopulation::square_lattice(3, 1, 1.0);
        assert_eq!(pop.len(), 9);
        assert!(pop.interaction_matrix[0][1] > 0.0);
        assert!(pop.interaction_matrix[0][3] > 0.0);
    }

    #[test]
    fn test_magnetization_uniform() {
        let mut pop = AgentPopulation::fully_connected(4, 1, 0.0);
        for a in &mut pop.agents { a.state[0] = 1.0; }
        let m = pop.magnetization();
        assert!((m[0] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_total_energy_nonnegative() {
        let pop = AgentPopulation::chain(3, 1, 0.5);
        assert!(pop.total_energy() >= 0.0);
    }

    #[test]
    fn test_random_agent_state_range() {
        let mut rng_val = 0.5f64;
        let mut rng = || { rng_val = (rng_val * 1.1) % 1.0; rng_val };
        let a = Agent::random_state(5, &mut rng, 0);
        assert_eq!(a.state.len(), 5);
    }
}
