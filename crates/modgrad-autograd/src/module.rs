//! DESIGN NOTE (not compiled) — the proper typed `Module` / PyTree layer.
//!
//! A first `Module` trait used a `ParamCursor` pulled inside `forward()` while
//! parameters were listed separately in `params()`. That coupled two methods by
//! *positional order* with no type-level link: if the order in `params()` ever
//! diverged from the `cur.next()` order in `forward()`, gradients would be
//! silently wrong. That is an unenforced invariant — exactly the footgun this
//! codebase avoids — so the cursor version was removed rather than patched.
//!
//! The correct design (deferred until it can be done right):
//!
//! * Make modules **generic over the element type** `N` — `Linear<N> { w: N, b: N }`
//!   — where `N: Num` abstracts the ops (`matmul`, `bias_add`, `gelu`, …). `Num`
//!   is implemented by `Value` (records on the tape → training) and by `Tensor`
//!   (eager, reusing `backend::ops` → inference). `forward` is then written ONCE
//!   over `self.w` / `self.b` and serves both eval and train — no duplicated
//!   forward, and no cursor: fields ARE the structure.
//!
//! * Derive flatten/unflatten with `#[derive(Module)]` so the parameter traversal
//!   is generated from the struct fields — guaranteeing it can never desync from
//!   the fields `forward` differentiates.
//!
//! Until then, models are written as plain functions over `value_and_grad`
//! (`fn f(params: &[Value], inputs: &[Value]) -> Value`), which has no hidden
//! cross-method ordering invariant — the caller references its own params
//! explicitly. See `tests/jax_like.rs`.
