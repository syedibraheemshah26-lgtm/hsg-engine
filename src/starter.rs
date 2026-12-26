//! Built-in starter corpus for the one-click "Train now" action.
//!
//! A new model is otherwise empty, so the very first training click has no
//! text to learn from. This module ships a small, true, hand-written corpus so
//! `POST /api/train/start` with an empty body produces a model that can
//! already answer questions. Anything pasted or crawled later is additive.
//!
//! Kept deliberately short. The engine recalls a continuation from an
//! 8-token rolling context window at 2048 bits, so context vectors from a
//! large corpus collide and recall degrades; measured exact-prefix recall
//! after consolidate + dream is ~60% at 21 sentences versus ~30% at 45.

/// One-line facts: each sentence is standalone so its trailing context window
/// is unique and its continuation is recallable.
pub const STARTER_CORPUS: &str = "\
HSG-Engine is a holographic sparse graph engine.
HSG-Engine is written in Rust.
HSG-Engine runs on the CPU and needs no GPU.
A hypervector is a long string of bits.
The sparse graph allocates a node on demand.
An observed edge records real training text.
A synthetic edge is produced by a dream cycle.
The dashboard listens on port 8080.
Alice owns a red car.
Bob owns a blue bike.
Carol owns a green boat.
Dave owns a yellow truck.
Water boils at 100 degrees Celsius.
Ice is simply frozen water.
The Sun is a star at the centre of our solar system.
The Earth orbits the Sun once a year.
A triangle has exactly three sides.
A circle has no corners at all.
Seven is a prime number.
Paris is a city in France.
Tokyo is a city in Japan.
";
