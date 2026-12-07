//! Portuguese labels of the visor panel (sensory channel names, units and hints).
//!
//! The owner reads the replay pages in Portuguese, so this file holds only user-facing
//! text and the unit conversion that goes with it; identifiers and logs stay English.
//! Every decoding here was checked against the shader that writes the channel
//! (`perception.wgsl`, `perception_temporal.wgsl`, `perception_motion.wgsl`,
//! `race_sense.wgsl`); a channel without a verified meaning is shown as "channel N".
//! Sides are named as they appear on the replay map (see REPORT: the simulator's
//! `left` wall probe is drawn on the map's right).
// check-language: off

use serde_json::{Value, json};

pub(super) const WAVE: usize = 192;
pub(super) const NO_GENOME_NAME: &str = "a gravação não nomeia o genoma";

pub(super) fn unreadable_genome(name: &str) -> String {
    format!("genoma {name} ausente ou ilegível")
}

/// One sensory channel as the panel shows it: `real = code * scale + offset` when
/// `unit` is not empty, otherwise the raw code is shown with `hint`.
fn channel(
    i: usize,
    family: &str,
    name: String,
    unit: &str,
    scale: f64,
    offset: f64,
    hint: &str,
) -> Value {
    json!({"i":i,"family":family,"name":name,"unit":unit,"scale":scale,"offset":offset,"hint":hint})
}

const VISION_HINT: &str = "código da visão: parede perto ≈ +55…+127, grama 0…+40, asfalto −128…−32 (quanto mais alto, mais perto/mais perigoso)";

pub(super) fn channel_table(periphery_copies_centre: bool) -> Vec<Value> {
    let mut out = Vec::with_capacity(WAVE);
    let slice = |k: usize, of: usize| format!("fatia {} de {} (1 = esquerda no mapa)", k + 1, of);
    for i in 0..WAVE {
        let v = match i {
            0..=7 => channel(
                i,
                "longe",
                format!("visão longe, {}", slice(i, 8)),
                "",
                1.0,
                0.0,
                VISION_HINT,
            ),
            8..=15 => channel(
                i,
                "perto",
                format!("visão perto, {}", slice(i - 8, 8)),
                "",
                1.0,
                0.0,
                VISION_HINT,
            ),
            16..=19 => {
                let deg = (i as f64 - 16.0 - 3.5) / 3.5 * 50.0;
                channel(
                    i,
                    "parede_angulo",
                    format!(
                        "parede a {:.0}° (negativo = esquerda no mapa); 0 = nada até 60 m",
                        deg
                    ),
                    "m",
                    -60.0 / 127.0,
                    60.0,
                    "distância da parede mais perto nesse ângulo, amostras de 3 a 60 m",
                )
            }
            20 => channel(
                i,
                "corpo",
                "combustível no tanque".into(),
                "%",
                100.0 / 127.0,
                0.0,
                "",
            ),
            21..=27 => channel(
                i,
                "movimento",
                format!("movimento visto na linha {} da visão", i - 21),
                "",
                1.0,
                0.0,
                "quanto a imagem dessa linha mudou desde o tick anterior",
            ),
            28..=31 => {
                let deg = (i as f64 - 24.0 - 3.5) / 3.5 * 50.0;
                channel(
                    i,
                    "obstaculo15",
                    format!("parede a 15 m no ângulo {:.0}°", deg),
                    "",
                    1.0,
                    0.0,
                    "0 = livre; maior = mais parede atravessando o caminho a 15 m",
                )
            }
            32..=39 => {
                let deg = (i as f64 - 32.0 - 3.5) / 3.5 * 50.0;
                channel(
                    i,
                    "direcao_pista",
                    format!(
                        "direção da pista a ~{:.0} m, ângulo {:.0}°",
                        10.0 + (i - 32) as f64 * 1.5,
                        deg
                    ),
                    "",
                    1.0,
                    0.0,
                    "diferença entre a direção do carro e a da pista ali (±127)",
                )
            }
            40..=47 => channel(
                i,
                "chao_perto",
                format!("chão à frente a {} m", 5 + (i - 40) * 5),
                "",
                1.0,
                0.0,
                "positivo = asfalto (+30…+60) ou parede (+64…+127); negativo = grama (−30…−60) ou buraco (−64…−127)",
            ),
            48..=55 => channel(
                i,
                "chao_longe",
                format!("chão à frente a {} m", 45 + (i - 48) * 15),
                "",
                1.0,
                0.0,
                "asfalto ≈ +30, grama ≈ +9, buraco ≈ −15, parede ≈ −30 (mais subida/inclinação)",
            ),
            64 => channel(
                i,
                "corpo",
                "alinhamento do carro com o movimento".into(),
                "",
                1.0 / 127.0,
                0.0,
                "1 = andando para frente, −1 = de ré",
            ),
            65 => channel(
                i,
                "corpo",
                "velocidade".into(),
                "km/h",
                3.6 / 2.0,
                0.0,
                "satura em 229 km/h",
            ),
            66 => channel(i, "corpo", "deslize lateral".into(), "m/s", 0.1, 0.0, ""),
            67 => channel(
                i,
                "corpo",
                "vida restante".into(),
                "%",
                100.0 / 127.0,
                0.0,
                "",
            ),
            68 => channel(
                i,
                "corpo",
                "giro do motor (fração do máximo)".into(),
                "%",
                100.0 / 127.0,
                0.0,
                "",
            ),
            69 => channel(i, "corpo", "marcha".into(), "", 1.0 / 20.0, 0.0, ""),
            70 => channel(
                i,
                "corpo",
                "temperatura do pneu (0 a 1)".into(),
                "",
                1.0 / 127.0,
                0.0,
                "",
            ),
            71 => channel(
                i,
                "corpo",
                "temperatura do motor".into(),
                "°C",
                130.0 / 127.0,
                20.0,
                "",
            ),
            72 => channel(
                i,
                "corpo",
                "quanto a curva dos próximos 30 m exige da aderência".into(),
                "%",
                100.0 / 127.0,
                0.0,
                "",
            ),
            73 => channel(i, "corpo", "na grama (−128 = sim)".into(), "", 1.0, 0.0, ""),
            74 => channel(
                i,
                "corpo",
                "volante virado (tamanho)".into(),
                "%",
                100.0 / 127.0,
                0.0,
                "",
            ),
            75 => channel(
                i,
                "corpo",
                "tempo parado (ticks, até 64)".into(),
                "ticks",
                64.0 / 127.0,
                0.0,
                "",
            ),
            76 => channel(
                i,
                "paredes",
                "parede à esquerda no mapa (amostra grossa, até 40 m)".into(),
                "m",
                40.0 / 127.0,
                0.0,
                "",
            ),
            77 => channel(
                i,
                "paredes",
                "parede à direita no mapa (amostra grossa, até 40 m)".into(),
                "m",
                40.0 / 127.0,
                0.0,
                "",
            ),
            82 => channel(
                i,
                "paredes",
                "parede à frente (amostras de 3 m, até 30 m)".into(),
                "m",
                -30.0 / 127.0,
                30.0,
                "",
            ),
            78 | 79 | 80 | 101 | 111 | 112 | 113 => {
                let at = match i {
                    78 => 40,
                    79 => 70,
                    80 => 120,
                    112 => 200,
                    101 => 260,
                    113 => 275,
                    _ => 350,
                };
                channel(
                    i,
                    "curva",
                    format!("curva da pista daqui a {at} m"),
                    "°",
                    90.0 / 127.0,
                    0.0,
                    "positivo = pista vira para a esquerda no mapa; satura em 90°",
                )
            }
            89 => channel(i, "corpo", "dando ré (127 = sim)".into(), "", 1.0, 0.0, ""),
            102..=104 => channel(
                i,
                "aproximacao",
                format!(
                    "parede se aproximando ({})",
                    ["lado esquerdo no mapa", "lado direito no mapa", "frente"][i - 102]
                ),
                "m/s",
                30.0 / 127.0,
                0.0,
                "positivo = chegando perto",
            ),
            105 => channel(
                i,
                "aproximacao",
                "tempo até bater (menor dos três, até 2 s)".into(),
                "s",
                -2.0 / 127.0,
                2.0,
                "",
            ),
            128..=143 => channel(
                i,
                "visao16",
                format!("visão em 16 fatias, {}", slice(i - 128, 16)),
                "",
                1.0,
                0.0,
                VISION_HINT,
            ),
            144..=159 => channel(
                i,
                "visao16b",
                if periphery_copies_centre {
                    format!(
                        "cópia da fatia {} (nesta corrida é igual a 128–143)",
                        i - 144 + 1
                    )
                } else {
                    format!("visão em 16 fatias, bloco 2, fatia {}", i - 144 + 1)
                },
                "",
                1.0,
                0.0,
                VISION_HINT,
            ),
            160..=191 => channel(
                i,
                "horizonte",
                format!(
                    "linha 7 da visão, ponto {} de 32 (coluna {})",
                    i - 159,
                    (i - 160) * 3
                ),
                "",
                1.0,
                0.0,
                VISION_HINT,
            ),
            _ => channel(
                i,
                "outros",
                format!("canal {i}"),
                "",
                1.0,
                0.0,
                "significado não verificado — mostrado só o número",
            ),
        };
        out.push(v);
    }
    out
}

pub(super) fn families() -> Value {
    json!([
        ["longe", "Visão longe (resumo)"],
        ["perto", "Visão perto (resumo)"],
        ["visao16", "Visão em 16 fatias"],
        ["visao16b", "Visão em 16 fatias (bloco 2)"],
        ["horizonte", "Linha do meio da visão"],
        ["movimento", "Movimento na imagem"],
        ["parede_angulo", "Parede por ângulo"],
        ["paredes", "Paredes ao lado e à frente"],
        ["aproximacao", "Parede se aproximando"],
        ["obstaculo15", "Parede a 15 m"],
        ["chao_perto", "Chão à frente (perto)"],
        ["chao_longe", "Chão à frente (longe)"],
        ["curva", "Curva à frente"],
        ["direcao_pista", "Direção da pista perto"],
        ["corpo", "Corpo"],
        ["outros", "Outros (sem nome verificado)"]
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channel_table_covers_every_channel_once_and_unverified_ones_say_so() {
        let table = channel_table(true);
        assert_eq!(table.len(), WAVE);
        for (i, ch) in table.iter().enumerate() {
            assert_eq!(ch["i"], i);
        }
        assert_eq!(table[81]["name"], "canal 81");
        assert_eq!(table[65]["unit"], "km/h");
        let families: Vec<String> = families()
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f[0].as_str().unwrap().to_owned())
            .collect();
        for ch in &table {
            assert!(families.contains(&ch["family"].as_str().unwrap().to_owned()));
        }
    }
}
// check-language: on
