/* visor-junto follow-up: Portuguese text for runs with --manual-reverse (only injected on
   those pages). The brain has a 4th command, the reverse request; the network view and
   the panels name it. Mutates VISOR_TEXT, which is loaded just before. */
/* check-language: off */
(function (root) {
  "use strict";
  const T = root.VISOR_TEXT; if (!T) return;
  const R = root.REPLAY_OBSERVATION?.reverse || {};
  const slot = Number.isInteger(R.slot) ? R.slot : 5;
  T.reverseName = "pedido de ré";
  const n = T.net;
  n.colL2 = ["camada 2 = 48 neurônios", `4 são os comandos (ré = neurônio ${slot});`, "44 não estão ligados a nada no carro"];
  n.colL2short = ["camada 2 (48)", "4 comandos"];
  n.colOut = ["comandos (4)"];
  n.howtoNative = n.howtoNative.map((l) => l.replace("48 neurônios — 3 deles são os comandos.", `48 neurônios — 4 deles são os comandos (o 4º, neurônio ${slot}, é o pedido de ré).`));
  n.howtoModular = n.howtoModular.map((l) => l.replace("os 3 comandos.", "os 4 comandos (o 4º é o pedido de ré)."));
  n.legendNative = n.legendNative.map(([k, t]) => [k, t.replace("3 são os comandos, 45 (pontos apagados)", `4 são os comandos (o pedido de ré é o neurônio ${slot}), 44 (pontos apagados)`)]);
  const mk = T.modularKind;
  T.modularKind = (...a) => mk(...a).replace("→ 3 comandos)", "→ 4 comandos; o 4º é o pedido de ré)");
  const kindModular = n.kindModular;
  n.kindModular = (...a) => kindModular(...a).replace("→ 3 comandos", "→ 4 comandos (o 4º é o pedido de ré)");
  T.rev = {
    title: "Pedido de ré (4º comando do cérebro)",
    value: (v, approx) => `${approx ? "≈ " : ""}${v}`,
    rule: (engage, kmh, release, shift) => `Regra: engata a ré quando o pedido passa de ${engage} com o carro abaixo de ${kmh} km/h; volta para a frente quando cai abaixo de ${release} (também abaixo de ${kmh} km/h); cada troca passa ${shift} s em neutro.`,
    ruleSource: (recorded) => recorded ? "(regra gravada nesta corrida)" : "(regra do código: statics.rs manual_reverse_step; esta gravação não traz a regra)",
    state: { forward: "frente", neutral: (s) => `trocando (neutro) ${s} s`, reverse: "ré" },
    stateLine: (state, gear) => `Estado agora: ${state} · marcha ${gear}`,
    askedNotEngaged: (v, kmh) => `pedido ${v} mas o carro está a ${kmh} km/h (precisa estar abaixo de 7,2 km/h para engatar)`,
    notAsked: (v) => `o cérebro não pediu ré: saída em ${v} (precisa passar de 0,5)`,
    shifting: (target, s) => `trocando para ${target === 1 ? "ré" : "frente"}: faltam ${s} s em neutro`,
    holding: (v) => `ré engatada; o pedido está em ${v} (solta abaixo de 0,3)`,
    releaseBlocked: (v, kmh) => `pedido caiu para ${v} (abaixo de 0,3) mas o carro está a ${kmh} km/h: só volta para a frente abaixo de 7,2 km/h`,
    dead: "o carro está morto (vida 0): nenhum comando chega mais às rodas. ",
    approx: "≈ valor lido da saída gravada com 8 bits (esta gravação é anterior ao campo exato body.manual_reverse)",
    gear: (code) => (code === 0 ? "R (ré)" : code === 1 ? "N (neutro)" : Number.isInteger(code) ? `${code - 1}ª (código ${code})` : "—"),
    gearbox: (mode, up, down, ceil, recorded) => mode === "auto"
      ? `Câmbio das marchas à frente AUTOMÁTICO (o cérebro não troca): sobe acima de ${up}% do giro, desce abaixo de ${down}%, teto ${ceil - 1}ª marcha (código ${ceil})${recorded ? "" : " — regra do código, não gravada nesta corrida"}.`
      : mode === "locked" ? "Câmbio das marchas à frente travado (não troca)." : "Câmbio neural: o cérebro pede as trocas (saídas 3 e 4).",
    rpm: (p) => `giro do motor: ${p}% do máximo`,
    pedalWords: (name, v, off) => `${name} ${v} = ${off}`,
    thrOff: "pé fora do acelerador", brkOff: "pé fora do freio",
    negativeNote: "Valor negativo num pedal NÃO é ré: só quer dizer pé fora daquele pedal. A ré é o 4º comando, “pedido de ré”.",
    applied: "aplicado nas rodas",
  };
})(typeof window !== "undefined" ? window : globalThis);
/* check-language: on */
