//! Epsilon expansion: perturbative RG near the critical dimension.
//!
//! Compute critical exponents as power series in ε = d_c - d.
//! For φ⁴ theory: d_c = 4, so ε = 4 - d.
//!
//! At one loop:
//!   β(g) = -ε g + (n+8)/(8π²) g²
//!   Fixed point: g* = 8π²ε/(n+8)

use serde::{Deserialize, Serialize};

/// Critical exponents computed from epsilon expansion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CriticalExponents {
    /// ν: correlation length exponent (ξ ~ |t|^{-ν}).
    pub nu: f64,
    /// η: anomalous dimension (G(r) ~ r^{-(d-2+η)}).
    pub eta: f64,
    /// γ: susceptibility exponent (χ ~ |t|^{-γ}).
    pub gamma: f64,
    /// α: specific heat exponent (C ~ |t|^{-α}).
    pub alpha: f64,
    /// β_m: magnetization exponent (M ~ (-t)^{β_m}).
    pub beta_m: f64,
    /// δ: critical isotherm exponent (M ~ h^{1/δ}).
    pub delta: f64,
    /// ε value used.
    pub epsilon: f64,
    /// Number of field components n.
    pub n_components: usize,
    /// Order of the expansion (1 = one-loop, 2 = two-loop).
    pub order: usize,
}

impl CriticalExponents {
    /// Compute critical exponents to one-loop order in ε = 4 - d.
    pub fn one_loop(epsilon: f64, n: usize) -> Self {
        // g* = ε * 8π² / (n + 8) simplified
        let g_star = epsilon / (1.0 + n as f64 / 8.0);

        // η = 0 at one loop (appears at two loops)
        let eta = 0.0;

        // ν = 1/2 + (n+2)ε / (4(n+8))
        let nu = 0.5 + (n as f64 + 2.0) * epsilon / (4.0 * (n as f64 + 8.0));

        // γ = ν(2 - η)
        let gamma = nu * (2.0 - eta);

        // α = 2 - dν = 2 - (4-ε)ν
        let alpha = 2.0 - (4.0 - epsilon) * nu;

        // β_m = ν(d - 2 + η)/2
        let d = 4.0 - epsilon;
        let beta_m = nu * (d - 2.0 + eta) / 2.0;

        // δ = (d + 2 - η)/(d - 2 + η)
        let delta = (d + 2.0 - eta) / (d - 2.0 + eta);

        Self { nu, eta, gamma, alpha, beta_m, delta, epsilon, n_components: n, order: 1 }
    }

    /// Compute critical exponents to two-loop order.
    pub fn two_loop(epsilon: f64, n: usize) -> Self {
        let one_loop = Self::one_loop(epsilon, n);

        // η = (n+2)ε² / (2(n+8)²) at two loops
        let eta = (n as f64 + 2.0) * epsilon * epsilon / (2.0 * (n as f64 + 8.0).powi(2));

        // ν corrected
        let nu = one_loop.nu + (n as f64 + 2.0) * (n as f64 + 4.0) * epsilon * epsilon
            / (8.0 * (n as f64 + 8.0).powi(2));

        let gamma = nu * (2.0 - eta);
        let d = 4.0 - epsilon;
        let alpha = 2.0 - d * nu;
        let beta_m = nu * (d - 2.0 + eta) / 2.0;
        let delta = (d + 2.0 - eta) / (d - 2.0 + eta);

        Self { nu, eta, gamma, alpha, beta_m, delta, epsilon, n_components: n, order: 2 }
    }

    /// Hyperscaling relation check: 2 - α = dν.
    pub fn hyperscaling_check(&self) -> f64 {
        let d = 4.0 - self.epsilon;
        (2.0 - self.alpha) - d * self.nu
    }

    /// Rushbrooke relation check: α + 2β_m + γ = 2.
    pub fn rushbrooke_check(&self) -> f64 {
        self.alpha + 2.0 * self.beta_m + self.gamma - 2.0
    }

    /// Widom relation check: γ = β_m(δ - 1).
    pub fn widom_check(&self) -> f64 {
        self.gamma - self.beta_m * (self.delta - 1.0)
    }

    /// Fisher relation check: γ = ν(2 - η).
    pub fn fisher_check(&self) -> f64 {
        self.gamma - self.nu * (2.0 - self.eta)
    }
}

/// Beta function for φ⁴ theory in d = 4 - ε dimensions.
/// β(g) = -εg + (n+8)/(8π²) g² + ...
pub fn beta_phi4(g: f64, epsilon: f64, n: usize, order: usize) -> f64 {
    let b1 = (n as f64 + 8.0) / (8.0 * std::f64::consts::PI * std::f64::consts::PI);
    let mut beta = -epsilon * g + b1 * g * g;

    if order >= 2 {
        // Two-loop contribution (simplified)
        let b2 = (3.0 * n as f64 + 14.0) / (8.0 * std::f64::consts::PI * std::f64::consts::PI).powi(2);
        beta += b2 * g * g * g;
    }

    beta
}

/// Fixed point coupling g* from epsilon expansion.
pub fn fixed_point_coupling(epsilon: f64, n: usize, order: usize) -> f64 {
    if epsilon <= 0.0 { return 0.0; }
    let b1 = (n as f64 + 8.0) / (8.0 * std::f64::consts::PI * std::f64::consts::PI);

    if order == 1 {
        epsilon / b1
    } else {
        // Two-loop
        let b2 = (3.0 * n as f64 + 14.0) / (8.0 * std::f64::consts::PI * std::f64::consts::PI).powi(2);
        let g1 = epsilon / b1;
        g1 - b2 * g1 * g1 / b1
    }
}

/// Compute correlation function exponent η.
pub fn compute_eta(epsilon: f64, n: usize) -> f64 {
    // η = (n+2)/(2(n+8)²) ε² at leading non-trivial order
    (n as f64 + 2.0) * epsilon * epsilon / (2.0 * (n as f64 + 8.0).powi(2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_one_loop_exponents_mean_field() {
        let exp = CriticalExponents::one_loop(0.0, 1);
        assert!((exp.nu - 0.5).abs() < 1e-10); // ε=0 → mean field
        assert!((exp.eta).abs() < 1e-10);
    }

    #[test]
    fn test_one_loop_exponents_d3() {
        let exp = CriticalExponents::one_loop(1.0, 1); // d=3, n=1 (Ising)
        assert!(exp.nu > 0.5); // ν > 1/2 for ε=1
    }

    #[test]
    fn test_two_loop_exponents() {
        let exp = CriticalExponents::two_loop(1.0, 1);
        assert!(exp.eta > 0.0); // η ≠ 0 at two loops
    }

    #[test]
    fn test_hyperscaling_relation() {
        let exp = CriticalExponents::one_loop(1.0, 1);
        assert!(exp.hyperscaling_check().abs() < 0.01);
    }

    #[test]
    fn test_rushbrooke_relation() {
        let exp = CriticalExponents::one_loop(1.0, 1);
        assert!(exp.rushbrooke_check().abs() < 0.01);
    }

    #[test]
    fn test_fisher_relation() {
        let exp = CriticalExponents::one_loop(0.5, 2);
        assert!(exp.fisher_check().abs() < 1e-10);
    }

    #[test]
    fn test_widom_relation() {
        let exp = CriticalExponents::one_loop(1.0, 1);
        assert!(exp.widom_check().abs() < 0.01);
    }

    #[test]
    fn test_beta_phi4_zero_coupling() {
        assert!((beta_phi4(0.0, 1.0, 1, 1)).abs() < 1e-10);
    }

    #[test]
    fn test_beta_phi4_fixed_point() {
        let g_star = fixed_point_coupling(1.0, 1, 1);
        let beta = beta_phi4(g_star, 1.0, 1, 1);
        assert!(beta.abs() < 1e-10);
    }

    #[test]
    fn test_fixed_point_coupling_positive() {
        let g = fixed_point_coupling(1.0, 1, 1);
        assert!(g > 0.0);
    }

    #[test]
    fn test_fixed_point_coupling_zero_dim() {
        let g = fixed_point_coupling(0.0, 1, 1);
        assert!((g).abs() < 1e-10);
    }

    #[test]
    fn test_compute_eta_d3_ising() {
        let eta = compute_eta(1.0, 1);
        assert!(eta > 0.0);
        assert!(eta < 0.1); // Small number
    }

    #[test]
    fn test_exponents_mean_field_n2() {
        let exp = CriticalExponents::one_loop(0.0, 2);
        assert!((exp.nu - 0.5).abs() < 1e-10);
    }
}
