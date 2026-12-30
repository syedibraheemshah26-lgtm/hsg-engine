//! HSG-Engine core library (Milestone 1).
//!
//! Bitwise Hyperdimensional Computing + a self-growing Hebbian sparse graph +
//! System-2 working-memory reasoning + deterministic symbolic triggers.

pub mod analogy;
pub mod cognition;
pub mod consolidate;
pub mod discourse;
pub mod dream;
pub mod graph;
pub mod hypervector;
pub mod ingest;
pub mod job;
pub mod lsh;
pub mod memory;
pub mod persist;
pub mod reason;
pub mod roles;
pub mod server;
pub mod standing;
pub mod starter;
pub mod subword;
pub mod symbolic;
pub mod tokenizer;
pub mod web;

pub use graph::{EdgeType, Horizon, NodeId, SparseGraph};
pub use hypervector::{BitWidth, HyperVector};
pub use reason::{Engine, ThinkConfig, ThoughtTrace};
pub use tokenizer::Tokenizer;
