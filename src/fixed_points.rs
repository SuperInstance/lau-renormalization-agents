//! Fixed points: stable (attractors) and unstable (critical) fixed points of RG flow.
//!
//! A fixed point K* satisfies R_b(K*) = K*.
//! - Stable: nearby flows converge to it (trivial or ordered phase).
//! - Unstable: nearby flows diverge from it (critical point).
//! - Saddle: some directions stable, some unstable.

use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// Type of fixed point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FixedPointType {
    /// All eigenvalues < 1 (sink/tractor).
    Stable,
    /// All eigenvalues > 1 (source/repeller).
    Unstable,
    /// Mixed: some relevant, some irrelevant.
    Saddle,
    /// Exactly at a bifurcation.
    Critical,
}

/// A fixed point of the RG transformation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FixedPoint {
    /// Coupling values at the fixed point.
    pub couplings: DVector<f64>,
    /// Eigenvalues of the linearized RG transformation.
    pub eigenvalues: DVector<f64>,
    /// Type of fixed point.
    pub fp_type: FixedPointType,
    /// Label (e.g., "Gaussian", "Wilson-Fisher", "Trivial").
    pub label: String,
    /// Spatial dimension where this fixed point exists.
    pub upper_critical_dim: Option<f64>,
}

impl FixedPoint {
    /// Gaussian fixed point: all couplings = 0.
    pub fn gaussian(n_couplings: usize) -> Self {
        Self {
            couplings: DVector::zeros(n_couplings),
            eigenvalues: DVector::from_vec(vec![1.0; n_couplings]),
            fp_type: FixedPointType::Critical,
            label: "Gaussian".into(),
            upper_critical_dim: Some(4.0),
        }
    }

    /// Trivial fixed point: T=0 (ordered) or T=∞ (disordered).
    pub fn trivial(temperature: f64, n_couplings: usize) -> Self {
        let mut couplings = DVector::zeros(n_couplings);
        couplings[0] = if temperature < f64::INFINITY { 1.0 / temperature } else { 0.0 };
        Self {
            couplings,
            eigenvalues: DVector::from_vec(vec![0.5; n_couplings]),
            fp_type: FixedPointType::Stable,
            label: if temperature < f64::INFINITY { "Ordered".into() } else { "Disordered".into() },
            upper_critical_dim: None,
        }
    }

    /// Wilson-Fisher fixed point in d = 4 - ε dimensions.
    pub fn wilson_fisher(epsilon: f64) -> Self {
        // At one loop: g* = ε * (n+8) / (n+8) simplified
        let g_star = epsilon * 3.0 / (16.0 * std::f64::consts::PI * std::f64::consts::PI);
        let couplings = DVector::from_vec(vec![g_star]);
        // Leading eigenvalue
        let eta = epsilon * epsilon / 54.0; // η = ε²/54 at leading order
        Self {
            couplings,
            eigenvalues: DVector::from_vec(vec![1.0 + eta]),
            fp_type: FixedPointType::Critical,
            label: "Wilson-Fisher".into(),
            upper_critical_dim: Some(4.0),
        }
    }

    /// Classify the fixed point from its eigenvalues.
    pub fn classify(eigenvalues: &DVector<f64>, tolerance: f64) -> FixedPointType {
        let mut n_relevant = 0;
        let mut n_irrelevant = 0;
        let mut n_marginal = 0;
        for &lambda in eigenvalues.iter() {
            if lambda > 1.0 + tolerance { n_relevant += 1; }
            else if lambda < 1.0 - tolerance { n_irrelevant += 1; }
            else { n_marginal += 1; }
        }
        if n_relevant > 0 && n_irrelevant > 0 { FixedPointType::Saddle }
        else if n_relevant > 0 { FixedPointType::Unstable }
        else if n_irrelevant > 0 { FixedPointType::Stable }
        else { FixedPointType::Critical }
    }

    /// Number of relevant directions (eigenvalues > 1).
    pub fn n_relevant(&self, tolerance: f64) -> usize {
        self.eigenvalues.iter().filter(|&&l| l > 1.0 + tolerance).count()
    }

    /// Number of irrelevant directions (eigenvalues < 1).
    pub fn n_irrelevant(&self, tolerance: f64) -> usize {
        self.eigenvalues.iter().filter(|&&l| l < 1.0 - tolerance).count()
    }

    /// Basin of attraction estimate (distance within which flow converges).
    pub fn basin_radius_estimate(&self) -> f64 {
        // Rough estimate: inverse of the largest eigenvalue magnitude
        let max_eig = self.eigenvalues.iter().cloned().fold(0.0f64, f64::max);
        if max_eig > 0.0 { 1.0 / max_eig } else { f64::INFINITY }
    }
}

/// Find fixed points of a simple RG transformation by iteration.
pub fn find_fixed_point_iterative(
    initial: &DVector<f64>,
    rg_step: &dyn Fn(&DVector<f64>) -> DVector<f64>,
    max_iter: usize,
    tolerance: f64,
) -> Option<FixedPoint> {
    let mut k = initial.clone();
    for _ in 0..max_iter {
        let k_next = rg_step(&k);
        if (k_next.clone() - &k).norm() < tolerance {
            // Found a fixed point
            let n = k.len();
            // Estimate eigenvalues via finite differences
            let mut eigenvalues = Vec::with_capacity(n);
            let eps = 1e-6;
            for i in 0..n {
                let mut k_plus = k.clone();
                let mut k_minus = k.clone();
                k_plus[i] += eps;
                k_minus[i] -= eps;
                let kp = rg_step(&k_plus);
                let km = rg_step(&k_minus);
                let deriv = (kp[i] - km[i]) / (2.0 * eps);
                eigenvalues.push(deriv);
            }
            let fp_type = FixedPoint::classify(&DVector::from_vec(eigenvalues.clone()), 0.01);
            return Some(FixedPoint {
                couplings: k,
                eigenvalues: DVector::from_vec(eigenvalues),
                fp_type,
                label: "Iterative".into(),
                upper_critical_dim: None,
            });
        }
        k = k_next;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gaussian_fixed_point() {
        let fp = FixedPoint::gaussian(3);
        assert_eq!(fp.couplings.len(), 3);
        assert_eq!(fp.label, "Gaussian");
    }

    #[test]
    fn test_trivial_fixed_point_ordered() {
        let fp = FixedPoint::trivial(0.1, 2);
        assert_eq!(fp.fp_type, FixedPointType::Stable);
        assert_eq!(fp.label, "Ordered");
    }

    #[test]
    fn test_trivial_fixed_point_disordered() {
        let fp = FixedPoint::trivial(f64::INFINITY, 2);
        assert_eq!(fp.label, "Disordered");
    }

    #[test]
    fn test_wilson_fisher_fixed_point() {
        let fp = FixedPoint::wilson_fisher(1.0);
        assert!(fp.couplings[0] > 0.0);
        assert_eq!(fp.label, "Wilson-Fisher");
    }

    #[test]
    fn test_classify_stable() {
        let eigs = DVector::from_vec(vec![0.5, 0.3]);
        assert_eq!(FixedPoint::classify(&eigs, 0.01), FixedPointType::Stable);
    }

    #[test]
    fn test_classify_unstable() {
        let eigs = DVector::from_vec(vec![2.0, 1.5]);
        assert_eq!(FixedPoint::classify(&eigs, 0.01), FixedPointType::Unstable);
    }

    #[test]
    fn test_classify_saddle() {
        let eigs = DVector::from_vec(vec![2.0, 0.5]);
        assert_eq!(FixedPoint::classify(&eigs, 0.01), FixedPointType::Saddle);
    }

    #[test]
    fn test_n_relevant_irrelevant() {
        let fp = FixedPoint {
            couplings: DVector::zeros(3),
            eigenvalues: DVector::from_vec(vec![2.0, 0.5, 1.0]),
            fp_type: FixedPointType::Saddle,
            label: "Test".into(),
            upper_critical_dim: None,
        };
        assert_eq!(fp.n_relevant(0.01), 1);
        assert_eq!(fp.n_irrelevant(0.01), 1);
    }

    #[test]
    fn test_basin_radius() {
        let fp = FixedPoint {
            couplings: DVector::zeros(1),
            eigenvalues: DVector::from_vec(vec![2.0]),
            fp_type: FixedPointType::Stable,
            label: "Test".into(),
            upper_critical_dim: None,
        };
        assert!((fp.basin_radius_estimate() - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_find_fixed_point_iterative() {
        // Simple RG: K' = K^2 (has fixed point at K=0 and K=1)
        let result = find_fixed_point_iterative(
            &DVector::from_vec(vec![0.0]),
            &|k: &DVector<f64>| DVector::from_vec(vec![k[0] * k[0]]),
            100,
            1e-8,
        );
        assert!(result.is_some());
        assert!((result.unwrap().couplings[0]).abs() < 1e-6);
    }
}
