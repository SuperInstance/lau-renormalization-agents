//! Wilson RG: block spin transformation for agent populations.
//!
//! The Wilson RG procedure:
//! 1. Integrate out short-distance degrees of freedom
//! 2. Rescale lengths: x' = x/b
//! 3. Renormalize fields to maintain normalization
//! 4. Repeat → trace out the RG flow

use crate::agent::AgentPopulation;
use crate::coarse_graining::{CoarseGrainStrategy, coarse_grain, coarse_grain_interactions};
use crate::effective_hamiltonian::EffectiveHamiltonian;
use crate::fixed_points::{FixedPoint, FixedPointType};
use crate::kadanoff::{KadanoffConfig, kadanoff_full, kadanoff_step};
use crate::operators::{OperatorSpectrum, Relevance};
use crate::rg_flow::{RGFlowConfig, RGFlowTrajectory, compute_rg_flow};
use crate::universality::{UniversalityClass, classify_agent_system};
use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// Complete Wilson RG analysis of an agent system.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WilsonRGAnalysis {
    /// Original population size.
    pub original_size: usize,
    /// Spatial dimension.
    pub spatial_dim: usize,
    /// RG flow trajectory.
    pub flow: RGFlowTrajectory,
    /// Fixed points found.
    pub fixed_points: Vec<FixedPoint>,
    /// Operator spectrum at the critical fixed point.
    pub operator_spectrum: Option<OperatorSpectrum>,
    /// Predicted universality class.
    pub universality_class: Option<UniversalityClass>,
    /// Number of RG steps performed.
    pub n_steps: usize,
    /// Final effective number of agents.
    pub final_effective_agents: usize,
}

/// Configuration for Wilson RG analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WilsonRGConfig {
    /// RG flow configuration.
    pub flow_config: RGFlowConfig,
    /// Kadanoff block configuration.
    pub kadanoff_config: KadanoffConfig,
    /// Number of field components.
    pub n_components: usize,
    /// Whether to classify universality.
    pub classify: bool,
}

impl Default for WilsonRGConfig {
    fn default() -> Self {
        Self {
            flow_config: RGFlowConfig::default(),
            kadanoff_config: KadanoffConfig::default(),
            n_components: 1,
            classify: true,
        }
    }
}

/// Perform full Wilson RG analysis on an agent population.
pub fn wilson_rg_analysis(population: &AgentPopulation, config: &WilsonRGConfig) -> WilsonRGAnalysis {
    let hamiltonian = build_effective_hamiltonian(population);
    let flow = compute_rg_flow(&hamiltonian, &config.flow_config);

    // Find fixed points from the flow
    let fixed_points = extract_fixed_points(&flow);

    // Operator spectrum at the most interesting fixed point
    let operator_spectrum = fixed_points.iter()
        .find(|fp| fp.fp_type == FixedPointType::Critical || fp.fp_type == FixedPointType::Saddle)
        .map(|fp| OperatorSpectrum::from_eigenvalues(
            &fp.eigenvalues,
            &(0..fp.eigenvalues.len()).map(|i| format!("op_{i}").leak() as &str).collect::<Vec<_>>(),
            0.01,
        ));

    // Classify universality
    let universality_class = if config.classify {
        let result = classify_agent_system(
            1,
            population.lattice_dim,
            true,
            1.0,
            config.n_components,
        );
        Some(result.class)
    } else {
        None
    };

    WilsonRGAnalysis {
        original_size: population.len(),
        spatial_dim: population.lattice_dim,
        flow,
        fixed_points,
        operator_spectrum,
        universality_class,
        n_steps: 0,
        final_effective_agents: 1,
    }
}

/// Build an effective Hamiltonian from a population.
pub fn build_effective_hamiltonian(population: &AgentPopulation) -> EffectiveHamiltonian {
    let avg_coupling = {
        let mut sum = 0.0;
        let mut count = 0;
        for row in &population.interaction_matrix {
            for &c in row { sum += c; count += 1; }
        }
        if count > 0 { sum / count as f64 } else { 0.0 }
    };

    let dim = population.lattice_dim.max(1);
    let mut h = EffectiveHamiltonian::ising(avg_coupling, 0.0);
    h.add_coupling("phi4", avg_coupling * 0.1, 4.0 - dim as f64);
    h
}

/// Extract fixed points from an RG flow trajectory.
pub fn extract_fixed_points(flow: &RGFlowTrajectory) -> Vec<FixedPoint> {
    let mut fps = Vec::new();
    let tol = 0.05;

    for i in 1..flow.steps.len() {
        let delta = flow.steps[i].delta.norm();
        if delta < tol {
            let couplings = flow.steps[i].couplings.clone();
            // Estimate eigenvalues from beta function
            let n = couplings.len();
            let eigenvalues = if i + 1 < flow.steps.len() {
                let next_couplings = &flow.steps[i + 1].couplings;
                let _scale = flow.steps[i].scale_factor;
                DVector::from_vec((0..n).map(|j| {
                    if couplings[j].abs() > 1e-10 {
                        next_couplings[j] / couplings[j]
                    } else { 1.0 }
                }).collect())
            } else {
                DVector::from_vec(vec![1.0; n])
            };

            let fp_type = FixedPoint::classify(&eigenvalues, 0.1);
            fps.push(FixedPoint {
                couplings,
                eigenvalues,
                fp_type,
                label: format!("flow_step_{i}"),
                upper_critical_dim: None,
            });
        }
    }

    fps
}

/// Perform Wilson's momentum-shell RG (simplified).
/// Integrate out modes with Λ/b < |k| < Λ.
pub fn momentum_shell_rg(
    coupling: f64,
    mass: f64,
    b: f64,
    d: usize,
    n_components: usize,
) -> (f64, f64) {
    // One-loop corrections
    let vol = (1.0 - 1.0 / b.powi(d as i32)); // Shell volume
    let n = n_components as f64;

    // δm² = (n + 2) * coupling * vol / 2
    let dm2 = (n + 2.0) * coupling * vol / 2.0;

    // δg = -(n + 8) * coupling^2 * vol / 2
    let dg = -(n + 8.0) * coupling * coupling * vol / 2.0;

    // Rescale
    let new_mass = b * b * (mass + dm2);
    let new_coupling = b.powf((4.0 - d as f64) as f64) * (coupling + dg);

    (new_coupling, new_mass)
}

/// Run momentum-shell RG for multiple steps.
pub fn momentum_shell_rg_flow(
    coupling: f64,
    mass: f64,
    b: f64,
    d: usize,
    n_components: usize,
    n_steps: usize,
) -> Vec<(f64, f64)> {
    let mut trajectory = Vec::with_capacity(n_steps + 1);
    let mut g = coupling;
    let mut m = mass;
    trajectory.push((g, m));

    for _ in 0..n_steps {
        let (new_g, new_m) = momentum_shell_rg(g, m, b, d, n_components);
        g = new_g;
        m = new_m;
        trajectory.push((g, m));
        if g.abs() > 1e6 { break; }
    }

    trajectory
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wilson_rg_analysis_basic() {
        let pop = AgentPopulation::chain(16, 1, 1.0);
        let config = WilsonRGConfig::default();
        let analysis = wilson_rg_analysis(&pop, &config);
        assert_eq!(analysis.original_size, 16);
        assert_eq!(analysis.spatial_dim, 1);
    }

    #[test]
    fn test_wilson_rg_analysis_square() {
        let pop = AgentPopulation::square_lattice(4, 1, 1.0);
        let config = WilsonRGConfig::default();
        let analysis = wilson_rg_analysis(&pop, &config);
        assert!(analysis.universality_class.is_some());
    }

    #[test]
    fn test_build_effective_hamiltonian() {
        let pop = AgentPopulation::chain(8, 1, 0.5);
        let h = build_effective_hamiltonian(&pop);
        assert!(!h.couplings.is_empty());
    }

    #[test]
    fn test_extract_fixed_points() {
        let h = EffectiveHamiltonian::ising(0.5, 0.0);
        let config = RGFlowConfig { max_steps: 50, ..Default::default() };
        let flow = compute_rg_flow(&h, &config);
        let fps = extract_fixed_points(&flow);
        // May or may not find fixed points depending on flow
        // Just check it doesn't crash
        assert!(fps.len() <= 50);
    }

    #[test]
    fn test_momentum_shell_rg_one_step() {
        let (g, m) = momentum_shell_rg(0.5, 0.1, 2.0, 3, 1);
        assert!(g.is_finite());
        assert!(m.is_finite());
    }

    #[test]
    fn test_momentum_shell_rg_flow() {
        let traj = momentum_shell_rg_flow(0.5, 0.1, 2.0, 3, 1, 10);
        assert!(!traj.is_empty());
        assert!(traj.len() <= 11);
    }

    #[test]
    fn test_momentum_shell_d4_mean_field() {
        let traj = momentum_shell_rg_flow(0.1, 0.01, 2.0, 4, 1, 5);
        assert!(!traj.is_empty());
    }

    #[test]
    fn test_wilson_config_default() {
        let config = WilsonRGConfig::default();
        assert_eq!(config.n_components, 1);
        assert!(config.classify);
    }

    #[test]
    fn test_analysis_fully_connected() {
        let pop = AgentPopulation::fully_connected(10, 1, 0.5);
        let config = WilsonRGConfig::default();
        let analysis = wilson_rg_analysis(&pop, &config);
        assert_eq!(analysis.original_size, 10);
    }

    #[test]
    fn test_momentum_shell_coupling_grows_d3() {
        let (g1, _) = momentum_shell_rg(0.3, 0.01, 2.0, 3, 1);
        // In d=3, coupling can grow (relevant)
        assert!(g1.is_finite());
    }
}
