//! visor-junto follow-up: the 4th brain command under `--manual-reverse` (the reverse
//! request, `race_action.wgsl` `raw_rev`). Pages of runs without it must keep their bytes,
//! so the drawn network learns the 4th output through text patches applied ONLY to the
//! copies of `brain_net_model.js` / `brain_net.js` injected into reverse pages; every
//! patch must match exactly once (a test guards against the sources drifting).

use super::invalid;
use std::io;

/// (find, replace) on `brain_net_model.js`.
const MODEL_PATCHES: &[(&str, &str)] = &[
    (
        "cfcShipped: !!ns.cfc_shipped };",
        "cfcShipped: !!ns.cfc_shipped, revQ: Number.isInteger(net.rev_l2) ? net.rev_l2 : null, revFin: ns.rev_fin || null, nOut: Number.isInteger(net.rev_l2) ? 4 : 3 };",
    ),
    (
        "return { kind: \"modular\", inputs: net.inputs, layers, mi: net.motor_in, M: f32(net.motor), mb: net.motor_bias,",
        "const revRow = net.rev ? f32(net.rev) : null, M0 = f32(net.motor), M = revRow ? new Float32Array(M0.length + net.motor_in) : M0;\n      if (revRow) { M.set(M0); M.set(revRow.subarray(0, net.motor_in), M0.length); }\n      return { kind: \"modular\", inputs: net.inputs, layers, mi: net.motor_in, M, mb: revRow ? [...net.motor_bias, revRow[net.motor_in]] : net.motor_bias, nOut: revRow ? 4 : 3, revFin: revRow ? ns.rev_fin || null : null,",
    ),
    (
        "const fin = [0, 1, 2].map((i) => readF32(bytes, fAt + i * 4));",
        "const fin = [0, 1, 2].map((i) => readF32(bytes, fAt + i * 4));\n    if (model.revFin) fin.push(Number.isFinite(model.revFin[k]) ? model.revFin[k] : NaN);",
    ),
    (
        "const outCheck = [0, 1, 2].map((q) => (model.beta ? NaN : l2out[q]));",
        "const outCheck = [0, 1, 2].map((q) => (model.beta ? NaN : l2out[q]));\n      if (model.revQ != null) outCheck.push(model.beta ? NaN : l2out[model.revQ]);",
    ),
    (
        "const sums = [0, 1, 2].map((q) => {",
        "const sums = Array.from({ length: model.nOut || 3 }, (_, q) => q).map((q) => {",
    ),
    (": [NaN, NaN, NaN];", ": sums.map(() => NaN);"),
    (
        "function outputTerms(model, s, q) {",
        "function outputTerms(model, s, q) {\n    if (model.kind === \"native\" && q === 3 && model.revQ != null) q = model.revQ;",
    ),
    (
        "function sensorShares(model, s, q) {",
        "function sensorShares(model, s, q) {\n    if (model.kind === \"native\" && q === 3 && model.revQ != null) q = model.revQ;",
    ),
    (
        "for (let q = 0; q < 3; q++) out.push({ node: { layer: \"o\", i: q }",
        "for (let q = 0; q < (model.nOut || 3); q++) out.push({ node: { layer: \"o\", i: q }",
    ),
    (
        "node: q < 3 ? { layer: \"o\", i: q } : { layer: \"l2\", i: q }",
        "node: q < 3 ? { layer: \"o\", i: q } : q === model.revQ ? { layer: \"o\", i: 3 } : { layer: \"l2\", i: q }",
    ),
    (
        "return [0, 1, 2].map((q) => ({ node: { layer: \"o\", i: q }",
        "return Array.from({ length: model.nOut || 3 }, (_, q) => q).map((q) => ({ node: { layer: \"o\", i: q }",
    ),
];

/// (find, replace) on `brain_net.js`.
const NET_PATCHES: &[(&str, &str)] = &[
    (
        "const outNames = T.motorNames;",
        "const outNames = model && model.nOut === 4 ? [...T.motorNames, T.reverseName] : T.motorNames;",
    ),
    (
        "const cmdY = [0, 1, 2].map((q) => top + H * (0.2 + 0.3 * q));",
        "const cmdY = outNames.map((_, q) => top + H * (outNames.length > 3 ? 0.14 + 0.24 * q : 0.2 + 0.3 * q));",
    ),
    (
        "for (let q = 0; q < 3; q++) nodes.set(\"o\" + q",
        "for (let q = 0; q < outNames.length; q++) nodes.set(\"o\" + q",
    ),
    (
        "for (let q = 3; q < 48; q++) nodes.set(\"l2\" + q",
        "for (let q = 3; q < 48; q++) if (q !== model?.revQ) nodes.set(\"l2\" + q",
    ),
    (
        "for (let q = 0; q < 3; q++) {",
        "for (let q = 0; q < outNames.length; q++) {",
    ),
    (
        "for (let q = 0; q < 3; q++) box.append(row({ layer: \"o\", i: q }",
        "for (let q = 0; q < outNames.length; q++) box.append(row({ layer: \"o\", i: q }",
    ),
];

fn apply(source: &str, patches: &[(&str, &str)], name: &str) -> io::Result<String> {
    let mut out = source.to_string();
    for (find, replace) in patches {
        let n = out.matches(find).count();
        if n != 1 {
            return Err(invalid(format!(
                "{name}: reverse patch matches {n} times (expected 1): {find}"
            )));
        }
        out = out.replacen(find, replace, 1);
    }
    Ok(out)
}

/// The network scripts for a reverse page: model and drawing with a 4th command.
pub(super) fn network_scripts() -> io::Result<(String, String)> {
    Ok((
        apply(
            include_str!("../assets/replay_player/brain_net_model.js"),
            MODEL_PATCHES,
            "brain_net_model.js",
        )?,
        apply(
            include_str!("../assets/replay_player/brain_net.js"),
            NET_PATCHES,
            "brain_net.js",
        )?,
    ))
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_reverse_patch_applies_exactly_once() {
        let (model, net) = super::network_scripts().expect("patches apply");
        assert!(model.contains("revQ") && model.contains("nOut"));
        assert!(net.contains("T.reverseName"));
    }
}
