//! RG flow: trajectory in parameter space as you zoom out.
//!
//! The RG transformation R_b maps K -> K' = R_b(K).
//! RG flow = repeated application, tracing a trajectory in coupling space.
//! Points flowing to the same fixed point = same universality class.

use crate::effective_hamiltonian::EffectiveHamiltonian;
use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// A single step in RG flow.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RGFlowStep {
    /// Step number.
    pub step: usize,
    /// Coupling vector at this step.
    pub couplings: DVector<f64>,
    /// Beta function values.
    pub beta: DVector<f64>,
    /// Change in coupling (delta K).
    pub delta: DVector<f64>,
    /// Rescaling factor applied.
    pub scale_factor: f64,
}

/// Complete RG flow trajectory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RGFlowTrajectory {
    /// Steps in the trajectory.
    pub steps: Vec<RGFlowStep>,
    /// Initial coupling vector.
    pub initial: DVector<f64>,
    /// Final coupling vector (None if diverged).
    pub final_couplings: Option<DVector<f64>>,
    /// Whether the flow converged.
    pub converged: bool,
    /// Number of steps to convergence.
    pub convergence_step: Option<usize>,
}

/// Configuration for RG flow computation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RGFlowConfig {
    /// Rescaling factor per step.
    pub scale_factor: f64,
    /// Maximum number of steps.
    pub max_steps: usize,
    /// Convergence tolerance.
    pub tolerance: f64,
    /// Step size (for numerical integration).
    pub dt: f64,
}

impl Default for RGFlowConfig {
    fn default() -> Self {
        Self { scale_factor: 2.0, max_steps: 100, tolerance: 1e-8, dt: 0.01 }
    }
}

/// Compute RG flow by repeated rescaling.
pub fn compute_rg_flow(
    hamiltonian: &EffectiveHamiltonian,
    config: &RGFlowConfig,
) -> RGFlowTrajectory {
    let mut h = hamiltonian.clone();
    let initial = h.coupling_vector();
    let mut steps = Vec::new();
    let mut converged = false;
    let mut convergence_step = None;

    for step in 0..config.max_steps {
        let couplings = h.coupling_vector();
        let beta_pairs = h.beta_functions();
        let beta = DVector::from_vec(beta_pairs.iter().map(|(_, v)| *v).collect());

        let h_next = h.rescale(config.scale_factor);
        let new_couplings = h_next.coupling_vector();
        let delta = &new_couplings - &couplings;

        steps.push(RGFlowStep {
            step,
            couplings: couplings.clone(),
            beta: beta.clone(),
            delta: delta.clone(),
            scale_factor: config.scale_factor,
        });

        // Check convergence
        if step > 0 && delta.norm() < config.tolerance {
            converged = true;
            convergence_step = Some(step);
            break;
        }

        h = h_next;
    }

    let final_couplings = steps.last().map(|s| s.couplings.clone());

    RGFlowTrajectory {
        steps,
        initial,
        final_couplings,
        converged,
        convergence_step,
    }
}

/// Linearized RG flow near a fixed point via the stability matrix.
/// T_ij = dK'_i / dK_j at the fixed point.
pub fn stability_matrix(
    hamiltonian: &EffectiveHamiltonian,
    perturbation: f64,
    scale_factor: f64,
) -> DVector<f64> {
    // Eigenvalues of the stability matrix = scaling dimensions
    let n = hamiltonian.couplings.len();
    let mut eigenvalues = Vec::with_capacity(n);

    for i in 0..n {
        let mut h_plus = hamiltonian.clone();
        let mut h_minus = hamiltonian.clone();
        h_plus.couplings[i].value += perturbation;
        h_minus.couplings[i].value -= perturbation;

        let k_plus = h_plus.rescale(scale_factor).coupling_vector();
        let k_minus = h_minus.rescale(scale_factor).coupling_vector();
        let _k0 = hamiltonian.rescale(scale_factor).coupling_vector();

        // dK'_i / dK_j approximated by finite difference in the i-th component
        let deriv = (k_plus[i] - k_minus[i]) / (2.0 * perturbation);
        eigenvalues.push(deriv);
    }

    DVector::from_vec(eigenvalues)
}

/// Classify eigenvalues of the stability matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum OperatorRelevance {
    Relevant,
    Irrelevant,
    Marginal,
}

/// Classify a scaling eigenvalue.
pub fn classify_eigenvalue(lambda: f64, tolerance: f64) -> OperatorRelevance {
    if lambda > 1.0 + tolerance { OperatorRelevance::Relevant }
    else if lambda < 1.0 - tolerance { OperatorRelevance::Irrelevant }
    else { OperatorRelevance::Marginal }
}

/// Compute flow speed (norm of beta function) at given couplings.
pub fn flow_speed(hamiltonian: &EffectiveHamiltonian) -> f64 {
    let betas = hamiltonian.beta_functions();
    let v: f64 = betas.iter().map(|(_, b)| b * b).sum();
    v.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rg_flow_basic() {
        let h = EffectiveHamiltonian::ising(0.5, 0.0);
        let config = RGFlowConfig { max_steps: 10, ..Default::default() };
        let traj = compute_rg_flow(&h, &config);
        assert!(!traj.steps.is_empty());
    }

    #[test]
    fn test_rg_flow_trajectory_has_initial() {
        let h = EffectiveHamiltonian::ising(0.5, 0.0);
        let config = RGFlowConfig { max_steps: 5, ..Default::default() };
        let traj = compute_rg_flow(&h, &config);
        assert!((traj.initial[0] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_rg_flow_steps_count() {
        let h = EffectiveHamiltonian::ising(0.5, 0.0);
        let config = RGFlowConfig { max_steps: 20, ..Default::default() };
        let traj = compute_rg_flow(&h, &config);
        assert!(traj.steps.len() <= 20);
    }

    #[test]
    fn test_stability_matrix_dimensions() {
        let h = EffectiveHamiltonian::ising(1.0, 0.0);
        let eigs = stability_matrix(&h, 0.01, 2.0);
        assert_eq!(eigs.len(), 2);
    }

    #[test]
    fn test_classify_relevant() {
        assert_eq!(classify_eigenvalue(2.0, 0.01), OperatorRelevance::Relevant);
    }

    #[test]
    fn test_classify_irrelevant() {
        assert_eq!(classify_eigenvalue(0.5, 0.01), OperatorRelevance::Irrelevant);
    }

    #[test]
    fn test_classify_marginal() {
        assert_eq!(classify_eigenvalue(1.0, 0.01), OperatorRelevance::Marginal);
    }

    #[test]
    fn test_flow_speed_nonnegative() {
        let h = EffectiveHamiltonian::ising(1.0, 0.5);
        assert!(flow_speed(&h) >= 0.0);
    }

    #[test]
    fn test_rg_flow_default_config() {
        let config = RGFlowConfig::default();
        assert_eq!(config.max_steps, 100);
        assert_eq!(config.scale_factor, 2.0);
    }

    #[test]
    fn test_rg_flow_final_couplings() {
        let h = EffectiveHamiltonian::ising(0.3, 0.1);
        let config = RGFlowConfig { max_steps: 5, ..Default::default() };
        let traj = compute_rg_flow(&h, &config);
        assert!(traj.final_couplings.is_some());
    }
}
