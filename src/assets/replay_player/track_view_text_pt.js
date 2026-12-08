/* User-facing text of the long-track view (visor-junto), in Portuguese by the owner's
   request; code and identifiers stay English. */
/* check-language: off */
(function (root) {
  "use strict";
  const T = {
    // piece types of the gauntlet / challenge tracks (`challenge_track::Kind::label`)
    kind: {
      "CONN": ["reta de ligação", "#5d7380"], "STRAIGHT": ["reta", "#b0bec5"], "S": ["S", "#f06292"],
      "S-CHAIN": ["S em sequência", "#f06292"], "S-GROW": ["S que abre", "#ec407a"], "U": ["U (180°)", "#ff7043"],
      "V": ["V / grampo", "#ffee58"], "L": ["L (90°)", "#66bb6a"], "CHICANE": ["chicane", "#ab47bc"],
      "DEC-RADIUS": ["raio decrescente (fecha)", "#26c6da"], "INC-RADIUS": ["raio crescente (abre)", "#42a5f5"],
      "SWEEPER": ["curva longa rápida", "#c0ca33"], "KINK": ["dobra (10–25°)", "#bcaaa4"],
      "CLOSE": ["fechamento da volta", "#e0e0e0"], "FILLER": ["arco de fechamento", "#bdbdbd"],
    },
    kindUnknown: (k) => [`peça ${k}`, "#9e9e9e"],
    turn: (deg, left) => `vira ${deg}° para a ${left ? "esquerda" : "direita"} no mapa`,
    wiggle: (deg) => `vai e volta (${deg}° de curva somados, saldo ~0°)`,
    straight: "sem curva",
    radius: (r) => `raio mais fechado ≈ ${r} m`,
    sectionTitle: "Pista",
    summary: (km, width, pieces, holes, density) => `Volta de ${km} km · largura ${width} m · ${pieces} peças · ${holes} células de buraco${density ? ` (densidade ${density}×)` : ""}.`,
    countsTitle: "Peças desta volta",
    onPiece: "O carro selecionado está em", onTour: "O passeio (câmera) está em",
    pieceOf: (i, n, from, to) => `peça ${i} de ${n} · de ${from} a ${to} m da largada`,
    nextPiece: (name, m) => `depois: ${name} em ${m} m`,
    nextHole: (m) => `próximo buraco: ${m} m à frente`,
    noHoleAhead: "nenhum buraco nesta volta",
    offTrack: (m) => `fora da linha do meio (${m} m dela)`,
    noFrame: "sem posição gravada neste tick",
    noPieces: "Esta gravação não tem a tabela de peças (rode com --piece-stats para ver o nome de cada trecho).",
    check: (text) => `Pista conferida com a gravação: ${text}`,
    checkBad: (text) => `ATENÇÃO — a pista desenhada NÃO foi conferida com a gravação (desenhada só porque pediram --allow-unverified-track): ${text}`,
    // camera
    follow: "Seguir carro (150 m)", tour: "Passear pela pista", fit: "Pista inteira",
    minimapTitle: "Volta inteira (clique para ir até o ponto)",
    tourChip: (name, m) => `passeio: ${name} · ${m} m da largada`,
    carChip: (car, name) => `carro ${car}: ${name}`,
    hole: "buraco", box: "caixa surpresa", boxHit: "caixa (batida)",
    // honest car
    honestTitle: "Carro honesto (o que o carro sente e faz)",
    life: "vida", lifeNoRegen: "vida (não volta: só gasta)", fuel: "combustível",
    pedals: "pedais", bothPedals: "ACELERADOR E FREIO JUNTOS", onlyThrottle: "só acelerador", onlyBrake: "só freio", noPedal: "nenhum pedal",
    asked: (name, a, b) => `${name}: pediu ${a} → aplicado ${b}`,
    askedNames: ["acelerador", "volante", "freio"],
    damage: "dano do carro", strain: "esforço do motor contra o freio", observedOnly: (being) => `dano e esforço: só do carro ${being} (o observado em detalhe)`,
    notRecorded: "não gravado",
    boxes: (n, cars) => `${n} caixas surpresa gravadas (${cars} carros).`,
    noBoxes: "Nenhuma caixa surpresa apareceu nesta geração.",
    rates: (thr, steer, brk) => `atuadores: acelerador ${thr}/s, volante ${steer}/s, freio ${brk}/s · sem teto e sem alisamento`,
  };
  root.TRACKVIEW_TEXT = T;
})(typeof window !== "undefined" ? window : globalThis);
/* check-language: on */
