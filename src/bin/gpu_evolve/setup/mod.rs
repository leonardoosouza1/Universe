//! Everything that runs ONCE per scenario before generation 0, in the original order:
//! `checks` (cross-flag refusals, derived plan) -> world -> GPU context -> population ->
//! the state carried across generations.

pub(crate) mod checks;
