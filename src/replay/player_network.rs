//! Weights and exact per-sample values for the visor's drawn network (the brain
//! view). Only built with `--observation`; pages without it stay byte-identical.
//!
//! Native brain (`gpu/brain.wgsl`): wave(192) -> L1(96) -> L2(48); L2 neurons 0..3 are
//! the motor commands. `l1_to_l2` (the i8 emission of L1) is recorded exactly, so the
//! L2 sum `sum_j w2[k,j] * l1_to_l2[j] / 127` and every term of it are exact. The L1
//! input of channels 0..96 is the wave itself when the sensory CfC is bypassed for that
//! channel (its recorded state is then always exactly zero) and `trunc(tanh(s) * 127)`
//! otherwise; the exact CfC state is shipped only when some channel is not bypassed.
//!
//! Modular brain (`gpu/modular.wgsl`): x = selected wave channels / 127, liquid/static
//! layers, motor = tanh(b + M . [x, h]). The layer state `h` is shipped when the
//! recorder wrote it (`"modular":{"layers":[{kind,width,state}]}`), NaN otherwise.

use super::base64;
use crate::gpu::evolution::Genome;
use crate::gpu::modular::LayerKind;
use serde_json::{Value, json};

const L1: usize = 96;
const L2: usize = 48;
const WAVE: usize = 192;

fn f32_b64(values: &[f32]) -> String {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    base64(&bytes)
}

/// What the page needs to draw and recompute the network; `None` when the genome does
/// not have the expected shape.
pub(super) fn describe(genome: &Genome, diag_meta: &Value) -> Option<Value> {
    if let Some(m) = &genome.modular {
        let mut in_dim = m.k();
        let mut layers = Vec::new();
        let mut state_off = 0usize;
        for l in &m.layers {
            layers.push(json!({
                "kind": if l.kind == LayerKind::Liquid { "liquid" } else { "static" },
                "width": l.width, "in_dim": in_dim, "tau_lo": l.tau_lo, "tau_hi": l.tau_hi,
                "state_off": state_off,
                "w_in": f32_b64(&l.w_in), "w_rec": f32_b64(&l.w_rec),
                "bias": l.bias, "tau": l.tau,
            }));
            in_dim += l.width;
            state_off += l.width;
        }
        return Some(json!({
            "kind": "modular", "inputs": m.inputs, "layers": layers,
            "motor_in": m.motor_in(), "motor": f32_b64(&m.motor), "motor_bias": m.motor_bias,
            "state_len": state_off,
        }));
    }
    if genome.l1.len() != L1 * WAVE || genome.l2.len() != L2 * L1 {
        return None;
    }
    let runtime = &diag_meta["brain_runtime"];
    let activation = |range: std::ops::Range<usize>| -> Vec<u32> {
        range
            .map(|i| {
                genome
                    .neuron_activation
                    .get(i)
                    .map_or(0, |v| (v + 0.5) as u32)
            })
            .collect()
    };
    Some(json!({
        "kind": "native", "l1": f32_b64(&genome.l1), "l2": f32_b64(&genome.l2),
        "l2_activation": activation(L1..L1 + L2),
        "activation_off": runtime["mechanisms_off"]["heterogeneous_activation"],
        "out_gain": runtime["output_gain"], "out_beta": runtime["output_fatigue_beta"],
        "norm_by_std": runtime["l2_normalisation_by_std"],
    }))
}

/// Per-sample exact values, collected while the stream is read.
#[derive(Default)]
pub(super) struct Samples {
    l1_to_l2: Vec<Option<Vec<i8>>>,
    finals: Vec<Option<[f32; 3]>>,
    l2_std: Vec<f32>,
    cfc: Vec<Option<Vec<f32>>>,
    modular: Vec<Option<Vec<f32>>>,
    same_genome: Vec<bool>,
}

fn f32_list(value: &Value) -> Option<Vec<f32>> {
    value
        .as_array()?
        .iter()
        .map(|v| v.as_f64().map(|v| v as f32))
        .collect()
}

impl Samples {
    pub(super) fn push(&mut self, row: &Value, same_genome: bool) {
        let stages = &row["stages"];
        self.l1_to_l2.push(
            stages["l1_to_l2"]
                .as_array()
                .filter(|a| a.len() == L1)
                .and_then(|a| {
                    a.iter()
                        .map(|v| v.as_i64().and_then(|v| i8::try_from(v).ok()))
                        .collect()
                }),
        );
        self.finals.push(
            f32_list(&stages["final_intent"])
                .filter(|v| v.len() >= 3)
                .map(|v| [v[0], v[1], v[2]]),
        );
        self.l2_std
            .push(stages["l2_std"].as_f64().map_or(f32::NAN, |v| v as f32));
        self.cfc
            .push(f32_list(&stages["cfc_state"]).filter(|v| v.len() == L1));
        let state = row["modular"]["layers"].as_array().map(|layers| {
            layers
                .iter()
                .flat_map(|l| f32_list(&l["state"]).unwrap_or_default())
                .collect::<Vec<f32>>()
        });
        self.modular.push(state);
        self.same_genome.push(same_genome);
    }

    /// Appends the exact block to `blob` and returns its description.
    pub(super) fn pack(self, net: &Value, blob: &mut Vec<u8>) -> Value {
        let n = self.finals.len();
        let state_len = net["state_len"].as_u64().unwrap_or(0) as usize;
        let modular = net["kind"] == "modular";
        // Channels whose CfC state is exactly zero in every sample: the CfC is bypassed
        // there (`liquid_bypass`) and L1 reads the wave itself.
        let cfc_live: Vec<bool> = (0..L1)
            .map(|i| self.cfc.iter().flatten().any(|s| s[i] != 0.0))
            .collect();
        let ship_cfc = !modular && cfc_live.iter().any(|v| *v);
        let i8_len = if modular { 0 } else { L1 };
        let f32_len = 5 + if modular {
            state_len
        } else if ship_cfc {
            L1
        } else {
            0
        };
        let i8_offset = blob.len();
        for k in 0..n {
            let codes = self.l1_to_l2[k].as_ref().filter(|_| !modular);
            for j in 0..i8_len {
                blob.push(codes.map_or(0, |c| c[j]) as u8);
            }
        }
        let f32_offset = blob.len();
        let mut state_samples = 0usize;
        let mut exact_samples = 0usize;
        for k in 0..n {
            let ok = self.same_genome[k] && self.finals[k].is_some();
            let final3 = self.finals[k].unwrap_or([f32::NAN; 3]);
            // Slots: 0..3 final_intent[0..3], 3 = valid (1 when this sample's exact values
            // can be used), 4 = l2_std (native), then the layer state or CfC state.
            let valid = ok && (modular || self.l1_to_l2[k].is_some());
            exact_samples += valid as usize;
            let mut values = vec![
                final3[0],
                final3[1],
                final3[2],
                if valid { 1.0 } else { 0.0 },
                self.l2_std[k],
            ];
            if modular {
                match self.modular[k]
                    .as_ref()
                    .filter(|s| s.len() == state_len && valid)
                {
                    Some(s) => {
                        state_samples += 1;
                        values.extend(s);
                    }
                    None => values.extend(std::iter::repeat_n(f32::NAN, state_len)),
                }
            } else if ship_cfc {
                values.extend(self.cfc[k].clone().unwrap_or_else(|| vec![f32::NAN; L1]));
            }
            debug_assert_eq!(values.len(), f32_len);
            for v in values {
                blob.extend(v.to_le_bytes());
            }
        }
        let mut out = json!({
            "i8": {"offset": i8_offset, "stride": i8_len},
            "f32": {"offset": f32_offset, "stride": f32_len},
            "exact_samples": exact_samples, "samples": n,
        });
        if modular {
            out["state_samples"] = json!(state_samples);
        } else {
            out["cfc_live"] = json!(cfc_live);
            out["cfc_shipped"] = json!(ship_cfc);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_at(blob: &[u8], at: usize) -> f32 {
        f32::from_le_bytes(blob[at..at + 4].try_into().unwrap())
    }

    #[test]
    fn native_weights_and_exact_samples_round_trip() {
        let genome = Genome::random(7);
        let meta = json!({"brain_runtime":{"output_gain":2.0,"output_fatigue_beta":0.0,
            "l2_normalisation_by_std":true,"mechanisms_off":{"heterogeneous_activation":false}}});
        let net = describe(&genome, &meta).expect("native net");
        assert_eq!(net["kind"], "native");
        assert_eq!(net["l2_activation"].as_array().unwrap().len(), L2);
        let mut l1 = vec![0i64; L1];
        l1[5] = -127;
        l1[6] = 42;
        let mut samples = Samples::default();
        let row = |cfc: f32| {
            json!({"stages":{"l1_to_l2":l1,"final_intent":[0.5,-0.25,0.75],
            "l2_std":0.8,"cfc_state":vec![cfc; L1]}})
        };
        samples.push(&row(0.0), true);
        samples.push(&row(0.0), false);
        let mut blob = vec![9u8; 3];
        let packed = samples.pack(&net, &mut blob);
        assert_eq!(packed["i8"]["offset"], 3);
        assert_eq!(blob[3 + 5] as i8, -127);
        assert_eq!(blob[3 + 6] as i8, 42);
        assert_eq!(
            packed["cfc_shipped"], false,
            "an all-zero CfC state means bypassed"
        );
        let f = packed["f32"]["offset"].as_u64().unwrap() as usize;
        assert_eq!(packed["f32"]["stride"], 5);
        assert_eq!(f32_at(&blob, f + 4), -0.25);
        assert_eq!(f32_at(&blob, f + 12), 1.0, "first sample valid");
        assert_eq!(f32_at(&blob, f + 16), 0.8);
        assert_eq!(f32_at(&blob, f + 20 + 12), 0.0, "other genome: invalid");
        assert_eq!(packed["exact_samples"], 1);
        // The shipped weights decode to the genome's, row-major.
        let bytes: Vec<u8> = {
            let text = net["l1"].as_str().unwrap();
            let mut out = Vec::new();
            let val = |c: u8| B64_INDEX.iter().position(|&x| x == c).unwrap() as u32;
            for chunk in text.as_bytes().chunks(4) {
                let n = chunk
                    .iter()
                    .take_while(|&&c| c != b'=')
                    .fold(0u32, |n, &c| (n << 6) | val(c))
                    << (6 * chunk.iter().filter(|&&c| c == b'=').count());
                let keep = 3 - chunk.iter().filter(|&&c| c == b'=').count();
                out.extend(&n.to_be_bytes()[1..1 + keep]);
            }
            out
        };
        assert_eq!(
            f32_at(&bytes, 4 * (3 * WAVE + 17)),
            genome.l1[3 * WAVE + 17]
        );
    }

    const B64_INDEX: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    #[test]
    fn live_cfc_channels_ship_their_state() {
        let genome = Genome::random(3);
        let net = describe(&genome, &Value::Null).unwrap();
        let mut cfc = vec![0.0f32; L1];
        cfc[2] = 0.5;
        let mut samples = Samples::default();
        samples.push(&json!({"stages":{"l1_to_l2":vec![0; L1],"final_intent":[0.0,0.0,0.0],"l2_std":1.0,"cfc_state":cfc}}), true);
        let mut blob = Vec::new();
        let packed = samples.pack(&net, &mut blob);
        assert_eq!(packed["cfc_shipped"], true);
        assert_eq!(packed["cfc_live"][2], true);
        assert_eq!(packed["cfc_live"][3], false);
        let f = packed["f32"]["offset"].as_u64().unwrap() as usize;
        assert_eq!(f32_at(&blob, f + 4 * (5 + 2)), 0.5);
    }

    #[test]
    fn modular_state_is_shipped_when_recorded_and_nan_otherwise() {
        use crate::gpu::modular::{LayerSpec, ModularBrain, parse_inputs};
        let mut genome = Genome::random(5);
        let inputs = parse_inputs("walls,speed").unwrap();
        genome.modular = Some(
            ModularBrain::random(&inputs, &LayerSpec::parse_list("liquid:3:1-8").unwrap(), 9)
                .unwrap(),
        );
        let net = describe(&genome, &Value::Null).unwrap();
        assert_eq!(net["kind"], "modular");
        assert_eq!(net["state_len"], 3);
        let mut samples = Samples::default();
        samples.push(
            &json!({"stages":{"final_intent":[0.1,0.2,0.3]},
            "modular":{"layers":[{"kind":"liquid","width":3,"state":[0.25,-0.5,0.125]}]}}),
            true,
        );
        samples.push(&json!({"stages":{"final_intent":[0.1,0.2,0.3]}}), true);
        let mut blob = Vec::new();
        let packed = samples.pack(&net, &mut blob);
        assert_eq!(packed["state_samples"], 1);
        let f = packed["f32"]["offset"].as_u64().unwrap() as usize;
        assert_eq!(packed["f32"]["stride"], 8);
        assert_eq!(f32_at(&blob, f + 4 * 6), -0.5);
        assert!(f32_at(&blob, f + 32 + 4 * 6).is_nan());
    }
}
