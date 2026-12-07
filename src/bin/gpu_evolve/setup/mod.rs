//! Everything that runs ONCE per scenario before generation 0, in the original order:
//! `checks` (cross-flag refusals, derived plan) -> `world` -> `gpu` (GPU context) ->
//! `population` -> `loop_state` (what is carried across generations).

pub(crate) mod checks;
pub(crate) mod gpu;
pub(crate) mod world;
#[allow(unused_imports)]
pub(crate) use checks::*;
#[allow(unused_imports)]
pub(crate) use gpu::*;
#[allow(unused_imports)]
pub(crate) use world::*;
pub(crate) mod loop_state;
pub(crate) mod population;
#[allow(unused_imports)]
pub(crate) use loop_state::*;
#[allow(unused_imports)]
pub(crate) use population::*;
