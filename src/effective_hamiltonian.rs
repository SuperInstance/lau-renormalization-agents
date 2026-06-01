//! Effective Hamiltonian: how agent dynamics change under coarse-graining.
//!
//! H_eff = sum_i K_i * O_i(s_eff)
//! where O_i are operators and K_i are coupling constants that flow under RG.

use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// A coupling constant in the effective Hamiltonian.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Coupling {
    pub name: String,
    pub value: f64,
    pub dimension: f64,
}

/// An effective Hamiltonian for coarse-grained agents.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EffectiveHamiltonian {
    /// Coupling constants K_i.
    pub couplings: Vec<Coupling>,
    /// Scaling dimension of the system (d).
    pub spatial_dim: usize,
    /// Number of field components (n).
    pub field_components: usize,
}

impl EffectiveHamiltonian {
    /// Create a minimal Hamiltonian with just mass and coupling.
    pub fn new(spatial_dim: usize, field_components: usize) -> Self {
        Self {
            couplings: vec![
                Coupling { name: "mass".into(), value: 1.0, dimension: 2.0 },
                Coupling { name: "phi4".into(), value: 0.0, dimension: 4.0 - spatial_dim as f64 },
            ],
            spatial_dim,
            field_components,
        }
    }

    /// Ising-like Hamiltonian: H = -J sum_<ij> s_i s_j - h sum_i s_i
    pub fn ising(j: f64, h: f64) -> Self {
        Self {
            couplings: vec![
                Coupling { name: "J".into(), value: j, dimension: 1.0 },
                Coupling { name: "h".into(), value: h, dimension: 1.0 + 1.0 }, // relevant
            ],
            spatial_dim: 1,
            field_components: 1,
        }
    }

    /// Mean-field agent Hamiltonian: H = -K/N (sum_i s_i)^2
    pub fn mean_field(k: f64, n_agents: usize) -> Self {
        Self {
            couplings: vec![
                Coupling { name: "K".into(), value: k, dimension: 0.0 },
            ],
            spatial_dim: 0,
            field_components: 1,
        }
    }

    /// Evaluate the Hamiltonian for given field configuration.
    pub fn evaluate(&self, field: &DVector<f64>) -> f64 {
        let mut h = 0.0;
        for c in &self.couplings {
            match c.name.as_str() {
                "mass" | "J" | "K" => {
                    h += c.value * field.dot(field);
                }
                "phi4" => {
                    h += c.value * field.dot(field).powi(2);
                }
                "h" => {
                    h -= c.value * field.sum();
                }
                "phi6" => {
                    h += c.value * field.dot(field).powi(3);
                }
                _ => {}
            }
        }
        h
    }

    /// Apply one RG step: rescale couplings by their scaling dimensions.
    pub fn rescale(&self, b: f64) -> Self {
        let new_couplings: Vec<Coupling> = self.couplings.iter().map(|c| {
            Coupling {
                name: c.name.clone(),
                value: c.value * b.powf(c.dimension),
                dimension: c.dimension,
            }
        }).collect();
        Self {
            couplings: new_couplings,
            spatial_dim: self.spatial_dim,
            field_components: self.field_components,
        }
    }

    /// Compute beta function dK/dl for each coupling.
    pub fn beta_functions(&self) -> Vec<(String, f64)> {
        self.couplings.iter().map(|c| {
            (c.name.clone(), c.dimension * c.value)
        }).collect()
    }

    /// Add a coupling to the Hamiltonian.
    pub fn add_coupling(&mut self, name: &str, value: f64, dimension: f64) {
        self.couplings.push(Coupling { name: name.into(), value, dimension });
    }

    /// Extract coupling vector.
    pub fn coupling_vector(&self) -> DVector<f64> {
        DVector::from_vec(self.couplings.iter().map(|c| c.value).collect())
    }

    /// Set couplings from a vector.
    pub fn set_coupling_vector(&mut self, v: &DVector<f64>) {
        for (i, val) in v.iter().enumerate() {
            if i < self.couplings.len() {
                self.couplings[i].value = *val;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hamiltonian_creation() {
        let h = EffectiveHamiltonian::new(2, 1);
        assert_eq!(h.couplings.len(), 2);
        assert_eq!(h.spatial_dim, 2);
    }

    #[test]
    fn test_ising_hamiltonian() {
        let h = EffectiveHamiltonian::ising(1.0, 0.0);
        assert_eq!(h.couplings.len(), 2);
    }

    #[test]
    fn test_mean_field_hamiltonian() {
        let h = EffectiveHamiltonian::mean_field(0.5, 100);
        assert_eq!(h.spatial_dim, 0);
    }

    #[test]
    fn test_evaluate_ising() {
        let h = EffectiveHamiltonian::ising(1.0, 0.5);
        let field = DVector::from_vec(vec![1.0, -1.0]);
        let e = h.evaluate(&field);
        assert!(e.is_finite());
    }

    #[test]
    fn test_rescale_preserves_structure() {
        let h = EffectiveHamiltonian::ising(1.0, 0.5);
        let h2 = h.rescale(2.0);
        assert_eq!(h2.couplings.len(), h.couplings.len());
        assert!(h2.couplings[0].value > h.couplings[0].value);
    }

    #[test]
    fn test_beta_functions() {
        let h = EffectiveHamiltonian::ising(1.0, 0.5);
        let betas = h.beta_functions();
        assert_eq!(betas.len(), 2);
    }

    #[test]
    fn test_coupling_vector() {
        let h = EffectiveHamiltonian::ising(1.0, 0.5);
        let v = h.coupling_vector();
        assert_eq!(v.len(), 2);
        assert!((v[0] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_set_coupling_vector() {
        let mut h = EffectiveHamiltonian::ising(1.0, 0.5);
        let v = DVector::from_vec(vec![2.0, 1.0]);
        h.set_coupling_vector(&v);
        assert!((h.couplings[0].value - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_add_coupling() {
        let mut h = EffectiveHamiltonian::new(3, 1);
        h.add_coupling("phi6", 0.1, 6.0 - 3.0);
        assert_eq!(h.couplings.len(), 3);
    }

    #[test]
    fn test_phi4_hamiltonian_evaluation() {
        let h = EffectiveHamiltonian::new(2, 1);
        let field = DVector::from_vec(vec![0.5]);
        let e = h.evaluate(&field);
        // mass * phi^2 + phi4 * phi^4
        let expected = 1.0 * 0.25 + 0.0 * 0.0625;
        assert!((e - expected).abs() < 1e-10);
    }
}
