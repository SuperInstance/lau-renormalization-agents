//! Universality classes: agents with different micro-dynamics but same RG fixed point
//! exhibit the same macro behavior.
//!
//! Only a few universality classes exist:
//! - Mean Field (d ≥ 4)
//! - Ising (n=1, d=2,3)
//! - XY (n=2, d=3)
//! - Heisenberg (n=3, d=3)
//! - Agent-specific: herding, flocking, consensus

use crate::epsilon_expansion::CriticalExponents;
use crate::fixed_points::FixedPoint;
use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// Known universality classes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum UniversalityClass {
    /// Mean-field theory (d ≥ 4).
    MeanField,
    /// Ising universality (Z₂ symmetry, n=1).
    Ising,
    /// XY universality (O(2) symmetry, n=2).
    XY,
    /// Heisenberg universality (O(3) symmetry, n=3).
    Heisenberg,
    /// O(n) general symmetry.
    On(usize),
    /// Percolation universality.
    Percolation,
    /// Agent herding: agents cluster into groups.
    AgentHerding,
    /// Agent flocking: alignment of agent directions.
    AgentFlocking,
    /// Agent consensus: convergence to shared opinion.
    AgentConsensus,
    /// Custom universality class.
    Custom { name: String, n_components: usize, symmetry_group: String },
}

impl UniversalityClass {
    /// Number of order parameter components.
    pub fn n_components(&self) -> usize {
        match self {
            UniversalityClass::MeanField => 1,
            UniversalityClass::Ising => 1,
            UniversalityClass::XY => 2,
            UniversalityClass::Heisenberg => 3,
            UniversalityClass::On(n) => *n,
            UniversalityClass::Percolation => 1,
            UniversalityClass::AgentHerding => 1,
            UniversalityClass::AgentFlocking => 2,
            UniversalityClass::AgentConsensus => 1,
            UniversalityClass::Custom { n_components, .. } => *n_components,
        }
    }

    /// Critical exponents for this class (ε = 4 - d).
    pub fn critical_exponents(&self, d: usize) -> CriticalExponents {
        let epsilon = (4.0 - d as f64).max(0.0);
        let n = self.n_components();
        if d >= 4 {
            // Mean-field
            CriticalExponents {
                nu: 0.5, eta: 0.0, gamma: 1.0, alpha: 0.0,
                beta_m: 0.5, delta: 3.0, epsilon: 0.0, n_components: n, order: 0,
            }
        } else {
            CriticalExponents::one_loop(epsilon, n)
        }
    }

    /// Upper critical dimension.
    pub fn upper_critical_dimension(&self) -> f64 {
        match self {
            UniversalityClass::Percolation => 6.0,
            _ => 4.0,
        }
    }

    /// Lower critical dimension.
    pub fn lower_critical_dimension(&self) -> f64 {
        match self {
            UniversalityClass::Ising => 1.0,
            UniversalityClass::XY => 2.0,
            UniversalityClass::Heisenberg => 2.0,
            UniversalityClass::On(n) => if *n <= 1 { 1.0 } else { 2.0 },
            UniversalityClass::AgentConsensus => 1.0,
            _ => 1.0,
        }
    }
}

impl std::fmt::Display for UniversalityClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            UniversalityClass::MeanField => write!(f, "Mean Field"),
            UniversalityClass::Ising => write!(f, "Ising (n=1)"),
            UniversalityClass::XY => write!(f, "XY (n=2)"),
            UniversalityClass::Heisenberg => write!(f, "Heisenberg (n=3)"),
            UniversalityClass::On(n) => write!(f, "O({n})"),
            UniversalityClass::Percolation => write!(f, "Percolation"),
            UniversalityClass::AgentHerding => write!(f, "Agent Herding"),
            UniversalityClass::AgentFlocking => write!(f, "Agent Flocking"),
            UniversalityClass::AgentConsensus => write!(f, "Agent Consensus"),
            UniversalityClass::Custom { name, .. } => write!(f, "Custom({name})"),
        }
    }
}

/// Result of classifying an agent system.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassificationResult {
    /// Predicted universality class.
    pub class: UniversalityClass,
    /// Confidence score (0-1).
    pub confidence: f64,
    /// Matching criteria that were satisfied.
    pub matching_criteria: Vec<String>,
    /// Agent system dimensionality.
    pub effective_dimension: f64,
    /// Number of order parameter components.
    pub order_parameter_dim: usize,
}

/// Classify an agent system into a universality class.
pub fn classify_agent_system(
    _n_agent_types: usize,
    spatial_dim: usize,
    has_symmetry: bool,
    interaction_range: f64,
    n_order_params: usize,
) -> ClassificationResult {
    let d_eff = if interaction_range > 10.0 { 0.0 } else { spatial_dim as f64 };
    let mut criteria = Vec::new();

    let class = if d_eff >= 4.0 || interaction_range > 10.0 {
        criteria.push("high_dimension_or_long_range".into());
        UniversalityClass::MeanField
    } else if n_order_params == 1 && has_symmetry {
        criteria.push("scalar_Z2".into());
        UniversalityClass::Ising
    } else if n_order_params == 2 {
        criteria.push("two_component".into());
        UniversalityClass::XY
    } else if n_order_params == 3 {
        criteria.push("three_component".into());
        UniversalityClass::Heisenberg
    } else if n_order_params > 3 {
        criteria.push(format!("n={n_order_params}"));
        UniversalityClass::On(n_order_params)
    } else {
        criteria.push("default".into());
        UniversalityClass::Ising
    };

    let confidence = if criteria.len() >= 2 { 0.9 } else { 0.7 };

    ClassificationResult {
        class,
        confidence,
        matching_criteria: criteria,
        effective_dimension: d_eff,
        order_parameter_dim: n_order_params,
    }
}

/// Check if two systems are in the same universality class by comparing RG fixed points.
pub fn same_universality_class(fp1: &FixedPoint, fp2: &FixedPoint, tolerance: f64) -> bool {
    if fp1.couplings.len() != fp2.couplings.len() { return false; }
    let diff = (&fp1.couplings - &fp2.couplings).norm();
    diff < tolerance
}

/// Registry of known universality classes and their properties.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UniversalityRegistry {
    pub classes: Vec<(UniversalityClass, CriticalExponents)>,
}

impl UniversalityRegistry {
    /// Create registry with standard classes.
    pub fn standard(d: usize) -> Self {
        let classes = vec![
            (UniversalityClass::MeanField, UniversalityClass::MeanField.critical_exponents(d)),
            (UniversalityClass::Ising, UniversalityClass::Ising.critical_exponents(d)),
            (UniversalityClass::XY, UniversalityClass::XY.critical_exponents(d)),
            (UniversalityClass::Heisenberg, UniversalityClass::Heisenberg.critical_exponents(d)),
            (UniversalityClass::AgentHerding, UniversalityClass::AgentHerding.critical_exponents(d)),
            (UniversalityClass::AgentFlocking, UniversalityClass::AgentFlocking.critical_exponents(d)),
            (UniversalityClass::AgentConsensus, UniversalityClass::AgentConsensus.critical_exponents(d)),
        ];
        Self { classes }
    }

    /// Find the best-matching class for given critical exponents.
    pub fn find_match(&self, nu: f64, eta: f64, tolerance: f64) -> Option<&UniversalityClass> {
        let mut best: Option<(f64, &UniversalityClass)> = None;
        for (class, exp) in &self.classes {
            let err = (exp.nu - nu).powi(2) + (exp.eta - eta).powi(2);
            if err < tolerance * tolerance {
                match best {
                    None => best = Some((err, class)),
                    Some((best_err, _)) if err < best_err => best = Some((err, class)),
                    _ => {}
                }
            }
        }
        best.map(|(_, c)| c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ising_n_components() {
        assert_eq!(UniversalityClass::Ising.n_components(), 1);
    }

    #[test]
    fn test_xy_n_components() {
        assert_eq!(UniversalityClass::XY.n_components(), 2);
    }

    #[test]
    fn test_heisenberg_n_components() {
        assert_eq!(UniversalityClass::Heisenberg.n_components(), 3);
    }

    #[test]
    fn test_critical_exponents_d3_ising() {
        let exp = UniversalityClass::Ising.critical_exponents(3);
        assert!(exp.nu > 0.5); // ε=1 → ν > 1/2
    }

    #[test]
    fn test_critical_exponents_d4_mean_field() {
        let exp = UniversalityClass::MeanField.critical_exponents(4);
        assert!((exp.nu - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_upper_critical_dim() {
        assert_eq!(UniversalityClass::Ising.upper_critical_dimension(), 4.0);
        assert_eq!(UniversalityClass::Percolation.upper_critical_dimension(), 6.0);
    }

    #[test]
    fn test_display() {
        assert_eq!(format!("{}", UniversalityClass::Ising), "Ising (n=1)");
        assert_eq!(format!("{}", UniversalityClass::XY), "XY (n=2)");
    }

    #[test]
    fn test_classify_mean_field() {
        let result = classify_agent_system(1, 5, true, 100.0, 1);
        assert_eq!(result.class, UniversalityClass::MeanField);
    }

    #[test]
    fn test_classify_ising() {
        let result = classify_agent_system(1, 3, true, 1.0, 1);
        assert_eq!(result.class, UniversalityClass::Ising);
    }

    #[test]
    fn test_classify_xy() {
        let result = classify_agent_system(1, 3, true, 1.0, 2);
        assert_eq!(result.class, UniversalityClass::XY);
    }

    #[test]
    fn test_same_universality_class() {
        let fp1 = FixedPoint::gaussian(2);
        let fp2 = FixedPoint::gaussian(2);
        assert!(same_universality_class(&fp1, &fp2, 0.01));
    }

    #[test]
    fn test_different_universality_class() {
        let fp1 = FixedPoint::gaussian(2);
        let fp2 = FixedPoint::wilson_fisher(1.0);
        assert!(!same_universality_class(&fp1, &fp2, 0.01));
    }

    #[test]
    fn test_registry_standard() {
        let reg = UniversalityRegistry::standard(3);
        assert_eq!(reg.classes.len(), 7);
    }

    #[test]
    fn test_registry_find_match() {
        let reg = UniversalityRegistry::standard(3);
        let exp = UniversalityClass::Ising.critical_exponents(3);
        let found = reg.find_match(exp.nu, exp.eta, 0.5);
        assert!(found.is_some());
    }

    #[test]
    fn test_agent_classes() {
        let herding = UniversalityClass::AgentHerding;
        assert_eq!(herding.n_components(), 1);
        let flocking = UniversalityClass::AgentFlocking;
        assert_eq!(flocking.n_components(), 2);
        let consensus = UniversalityClass::AgentConsensus;
        assert_eq!(consensus.n_components(), 1);
    }
}
