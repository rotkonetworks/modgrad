//! REMOVED (design note, not compiled).
//!
//! An earlier iteration exposed an operator-overloaded `Value` handle backed by
//! `Rc<RefCell<Tape>>`, so forward code could read `a * b + c`. That was removed
//! on purpose: it is exactly the two things modgrad's design rejects —
//!
//! * `Rc<Tape>` is a **shared/global tape** ("no implicit graph, no global tape");
//! * `RefCell` is a **lock** — runtime-checked mutual exclusion — against the
//!   codebase's lock-avoidance; and operator overloading that silently records to
//!   that shared tape is the "magic" that "pure functions over magic" rejects.
//!
//! The lock-free surface keeps the owned graph (`Tape` = `Vec<Node>`, data) and
//! threads it explicitly as `&mut Tape` (a compile-time borrow, zero runtime
//! cost), the same way `State` is threaded. You write `t.matmul(a, b)` instead of
//! `a.matmul(b)`; less sugar, zero magic, no lock. See `transform.rs`.
