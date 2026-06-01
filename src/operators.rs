//! Operators: relevant, irrelevant, and marginal perturbations.
//!
//! Near a fixed point, perturbations δK_i evolve as δK_i' = λ_i δK_i.
//! - Relevant (λ > 1): grows under RG → changes macro behavior
//! - Irrelevant (λ < 1): shrinks under RG → doesn't affect macro behavior
//! - Marginal (λ = 1): borderline → need higher-order analysis

use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// Classification of an operator's relevance under RG.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Relevance {
    /// λ > 1: grows under coarse-graining, changes macro behavior.
    Relevant,
    /// λ < 1: shrinks, doesn't affect macro behavior.
    Irrelevant,
    /// λ = 1: needs higher-order analysis.
    Marginal,
    /// λ = 1 with log corrections (marginally relevant).
    MarginallyRelevant,
    /// λ = 1 with log corrections (marginally irrelevant).
    MarginallyIrrelevant,
}

impl std::fmt::Display for Relevance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Relevance::Relevant => write!(f, "relevant"),
            Relevance::Irrelevant => write!(f, "irrelevant"),
            Relevance::Marginal => write!(f, "marginal"),
            Relevance::MarginallyRelevant => write!(f, "marginally relevant"),
            Relevance::MarginallyIrrelevant => write!(f, "marginally irrelevant"),
        }
    }
}

/// An RG operator: a perturbation near a fixed point.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Operator {
    /// Operator name.
    pub name: String,
    /// Scaling eigenvalue λ.
    pub eigenvalue: f64,
    /// Relevance classification.
    pub relevance: Relevance,
    /// Scaling dimension y (λ = b^y).
    pub scaling_dimension: f64,
    /// Whether this is a symmetry-breaking perturbation.
    pub breaks_symmetry: bool,
}

impl Operator {
    /// Create a new operator from its eigenvalue.
    pub fn new(name: &str, eigenvalue: f64, tolerance: f64) -> Self {
        let relevance = Self::classify(eigenvalue, tolerance);
        let scaling_dimension = if eigenvalue > 0.0 { eigenvalue.ln() } else { 0.0 };
        Self {
            name: name.into(),
            eigenvalue,
            relevance,
            scaling_dimension,
            breaks_symmetry: false,
        }
    }

    /// Classify an eigenvalue.
    pub fn classify(lambda: f64, tolerance: f64) -> Relevance {
        if lambda > 1.0 + tolerance { Relevance::Relevant }
        else if lambda < 1.0 - tolerance { Relevance::Irrelevant }
        else { Relevance::Marginal }
    }

    /// The temperature operator (relevant, breaks no symmetry).
    pub fn temperature(eigenvalue: f64) -> Self {
        Self {
            name: "temperature".into(),
            eigenvalue,
            relevance: Relevance::Relevant,
            scaling_dimension: eigenvalue.ln().max(0.0),
            breaks_symmetry: false,
        }
    }

    /// The magnetic field operator (relevant, breaks Z2 symmetry).
    pub fn magnetic_field(eigenvalue: f64) -> Self {
        Self {
            name: "magnetic_field".into(),
            eigenvalue,
            relevance: Relevance::Relevant,
            scaling_dimension: eigenvalue.ln().max(0.0),
            breaks_symmetry: true,
        }
    }

    /// A phi^4 operator (can be relevant or irrelevant depending on dimension).
    pub fn phi4(eigenvalue: f64) -> Self {
        let relevance = if eigenvalue > 1.01 { Relevance::Relevant }
            else if eigenvalue < 0.99 { Relevance::Irrelevant }
            else { Relevance::Marginal };
        Self {
            name: "phi4".into(),
            eigenvalue,
            relevance,
            scaling_dimension: eigenvalue.ln().max(0.0),
            breaks_symmetry: false,
        }
    }

    /// How much this operator grows after `n` RG steps with rescaling factor `b`.
    pub fn growth_after_steps(&self, b: f64, n: usize) -> f64 {
        self.eigenvalue.powi(n as i32) * b.powi(n as i32)
    }
}

/// Spectrum of operators at a fixed point.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OperatorSpectrum {
    /// All operators.
    pub operators: Vec<Operator>,
    /// Number of relevant operators (= codimension of critical surface).
    pub n_relevant: usize,
    /// Number of irrelevant operators.
    pub n_irrelevant: usize,
    /// Number of marginal operators.
    pub n_marginal: usize,
}

impl OperatorSpectrum {
    /// Build spectrum from eigenvalues.
    pub fn from_eigenvalues(eigenvalues: &DVector<f64>, names: &[&str], tolerance: f64) -> Self {
        let operators: Vec<Operator> = eigenvalues.iter().enumerate().map(|(i, &lambda)| {
            let name = names.get(i).unwrap_or(&"unknown");
            Operator::new(name, lambda, tolerance)
        }).collect();

        let n_relevant = operators.iter().filter(|o| matches!(o.relevance, Relevance::Relevant)).count();
        let n_irrelevant = operators.iter().filter(|o| matches!(o.relevance, Relevance::Irrelevant)).count();
        let n_marginal = operators.iter().filter(|o| matches!(o.relevance, Relevance::Marginal)).count();

        Self { operators, n_relevant, n_irrelevant, n_marginal }
    }

    /// Relevant operators only.
    pub fn relevant_operators(&self) -> Vec<&Operator> {
        self.operators.iter().filter(|o| matches!(o.relevance, Relevance::Relevant)).collect()
    }

    /// Irrelevant operators only.
    pub fn irrelevant_operators(&self) -> Vec<&Operator> {
        self.operators.iter().filter(|o| matches!(o.relevance, Relevance::Irrelevant)).collect()
    }

    /// Critical surface codimension = number of relevant operators.
    pub fn critical_codimension(&self) -> usize {
        self.n_relevant
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_operator_relevant() {
        let op = Operator::new("test", 2.0, 0.01);
        assert_eq!(op.relevance, Relevance::Relevant);
    }

    #[test]
    fn test_operator_irrelevant() {
        let op = Operator::new("test", 0.5, 0.01);
        assert_eq!(op.relevance, Relevance::Irrelevant);
    }

    #[test]
    fn test_operator_marginal() {
        let op = Operator::new("test", 1.0, 0.01);
        assert_eq!(op.relevance, Relevance::Marginal);
    }

    #[test]
    fn test_temperature_operator() {
        let op = Operator::temperature(2.0);
        assert!(!op.breaks_symmetry);
        assert_eq!(op.relevance, Relevance::Relevant);
    }

    #[test]
    fn test_magnetic_field_operator() {
        let op = Operator::magnetic_field(1.5);
        assert!(op.breaks_symmetry);
    }

    #[test]
    fn test_phi4_operator_relevant() {
        let op = Operator::phi4(1.1);
        assert_eq!(op.relevance, Relevance::Relevant);
    }

    #[test]
    fn test_phi4_operator_irrelevant() {
        let op = Operator::phi4(0.5);
        assert_eq!(op.relevance, Relevance::Irrelevant);
    }

    #[test]
    fn test_growth_after_steps() {
        let op = Operator::new("test", 2.0, 0.01);
        let growth = op.growth_after_steps(2.0, 3);
        assert!(growth > 1.0);
    }

    #[test]
    fn test_operator_spectrum() {
        let eigs = DVector::from_vec(vec![2.0, 0.5, 1.0]);
        let spec = OperatorSpectrum::from_eigenvalues(&eigs, &["t", "phi6", "phi4"], 0.01);
        assert_eq!(spec.n_relevant, 1);
        assert_eq!(spec.n_irrelevant, 1);
        assert_eq!(spec.n_marginal, 1);
    }

    #[test]
    fn test_spectrum_relevant_operators() {
        let eigs = DVector::from_vec(vec![2.0, 1.5, 0.5]);
        let spec = OperatorSpectrum::from_eigenvalues(&eigs, &["a", "b", "c"], 0.01);
        assert_eq!(spec.relevant_operators().len(), 2);
    }

    #[test]
    fn test_spectrum_critical_codimension() {
        let eigs = DVector::from_vec(vec![2.0, 1.5, 0.5]);
        let spec = OperatorSpectrum::from_eigenvalues(&eigs, &["a", "b", "c"], 0.01);
        assert_eq!(spec.critical_codimension(), 2);
    }

    #[test]
    fn test_relevance_display() {
        assert_eq!(format!("{}", Relevance::Relevant), "relevant");
        assert_eq!(format!("{}", Relevance::Irrelevant), "irrelevant");
        assert_eq!(format!("{}", Relevance::Marginal), "marginal");
    }
}
