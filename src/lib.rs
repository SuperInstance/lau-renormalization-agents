//! # lau-renormalization-agents
//!
//! Wilson's renormalization group applied to agent systems.
//! Coarse-graining agent behavior reveals universal structure.
//!
//! When you zoom out from individual agent decisions, you see collective behavior.
//! The renormalization group tracks how agent dynamics change under coarse-graining.
//! Fixed points of RG flow = universal agent behavior classes.

pub mod agent;
pub mod coarse_graining;
pub mod effective_hamiltonian;
pub mod epsilon_expansion;
pub mod fixed_points;
pub mod kadanoff;
pub mod operators;
pub mod rg_flow;
pub mod universality;
pub mod wilson_rg;

pub use agent::*;
pub use coarse_graining::*;
pub use effective_hamiltonian::*;
pub use epsilon_expansion::*;
pub use fixed_points::*;
pub use kadanoff::*;
pub use operators::*;
pub use rg_flow::*;
pub use universality::*;
pub use wilson_rg::*;
