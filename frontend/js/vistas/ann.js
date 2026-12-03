/* Red neuronal (MLP en Keras): zoom semántico red → grupo de neuronas → neurona,
 * atribuciones con Integrated Gradients y regiones del input (árbol sustituto).
 * El backend calcula las activaciones, las atribuciones y la región; aquí se agregan y dibujan. */
(function () {
  "use strict";
  let xai, EST, N, capas, ocultas, nOcultas, variables, colsPorVar, S, predBase;

  function configurar(est) {
    EST = est;
    N = est.estructura;
    capas = N.capas;                 // [{W: [salida][entrada], b}]
    ocultas = N.ocultas;
    nOcultas = ocultas.length;
    variables = N.variables;
    colsPorVar = {};
    N.columnas.forEach((c, i) => (colsPorVar[c.var] = colsPorVar[c.var] || []).push(i));
    S = N.sustituto;
    predBase = N.pred_base;
  }
  const aPuntos = (s) => s * N.y_escala + N.y_media;

  /* ---------- análisis de la instancia ---------- */
  function analizar(t) {
    const x = t.x;
    const f = { pre: t.pre, act: t.act };
    const res = { f, pred: t.prediccion, grupos: [], flujos: [] };
    ocultas.forEach((capa, li) => {
      const a = f.act[li];
      res.grupos.push(capa.grupos.map((g) => {
        const m = g.neuronas.length ? g.neuronas.reduce((s, j) => s + a[j], 0) / g.neuronas.length : 0;
        const activas = g.neuronas.filter((j) => a[j] > 0).length;
        return { media: m, intensidad: g.p95 > 0 ? Math.min(1.4, m / g.p95) : 0, activas };
      }));
    });
    // flujo entrada (variable) → grupos de la 1ª oculta: aporte a la pre-activación (z) de sus neuronas.
    // Incluye las neuronas apagadas: así se ve qué variables las empujan bajo cero.
    res.flujos.push(variables.map((v) => ocultas[0].grupos.map((g) => {
      let s = 0;
      for (const j of g.neuronas) for (const c of colsPorVar[v] || []) s += capas[0].W[j][c] * x[c];
      return s;
    })));
    // grupos de la capa li → grupos de la capa li+1
    for (let li = 0; li < nOcultas - 1; li++) {
      const aIn = f.act[li];
      res.flujos.push(ocultas[li].grupos.map((ga) => ocultas[li + 1].grupos.map((gb) => {
        let s = 0;
        for (const j of gb.neuronas) for (const i of ga.neuronas) s += capas[li + 1].W[j][i] * aIn[i];
        return s;
      })));
    }
    // última oculta → salida, en puntos PAES (descomposición exacta de la capa de salida)
    const aU = f.act[nOcultas - 1], Wo = capas[nOcultas].W[0];
    res.aporteSalida = ocultas[nOcultas - 1].grupos.map((g) => g.neuronas.reduce((s, j) => s + Wo[j] * aU[j], 0) * N.y_escala);
    res.sesgoSalida = aPuntos(capas[nOcultas].b[0]);
    return res;
  }

  /* ---------- textos ---------- */
  function nombreColumna(i) {
    const c = N.columnas[i];
    const n = App.nombreVar(c.var);
    if (c.tipo === "onehot") return `${n} = ${App.etiqueta(c.var, c.cat)}`;
    if (c.tipo === "target") return `${n} (media M1 codificada)`;
    return n;
  }
  function nombreGrupo(li, g) {
    const gr = ocultas[li].grupos[g];
    return gr.inactivas ? `O${li + 1} · casi inactivas` : `O${li + 1} · G${g + 1}`;
  }
  function resumenGrupo(gr) {
    if (gr.inactivas) return "casi nunca se activan";
    return gr.corr_vars.slice(0, 2).map((c) => (c.r > 0 ? "↑" : "↓") + c.etq.replace(" (media M1 codificada)", "")).join(", ");
  }
  function frase(cv) {
    return cv.map((c) => `${c.etq} ${c.r > 0 ? "alto" : "bajo"} (r = ${App.fmt(c.r, 2)})`).join(", ");
  }

  /* ---------- montaje ---------- */
  let cont, nivel, ctxActual, analisis;

  const EPOCAS_NOTEBOOK = 30;   // fit_kwargs={'epochs': 30, ...} en is.ipynb (no se optimiza)
  function montar(c) {
    cont = c;
    nivel = nivel || { tipo: "red" };
    const m = { ...EST.metricas_test, params: EST.params };
    // los hiperparámetros de la red vienen anidados en model_kwargs (is.ipynb); las épocas son fijas en el notebook
    const kw = { ...(m.params || {}), ...((m.params || {}).model_kwargs || {}), ...((m.params || {}).fit_kwargs || {}) };
    c.append(App.el("section", { class: "tarjeta cabecera-modelo" },
      App.el("div", {},
        App.el("h3", {}, "Red neuronal (MLP)"),
        App.el("p", {}, `${N.columnas.length} entradas → ${ocultas.map((o) => o.n).join(" → ")} neuronas ReLU → 1 salida. ` +
          "Mostrar cada neurona no es legible, así que la vista agrupa las neuronas que se activan juntas en el entrenamiento " +
          "(k-means sobre sus activaciones). Haz clic en un grupo para bajar a sus neuronas y en una neurona para ver sus pesos.")),
      App.el("div", { class: "chips" },
        App.el("span", { class: "chip" }, "Capas ", App.el("b", {}, [N.columnas.length, ...ocultas.map((o) => o.n), 1].join("·"))),
        App.el("span", { class: "chip" }, "dropout ", App.el("b", {}, String(kw.dropout ?? "–"))),
        App.el("span", { class: "chip" }, "learning rate ", App.el("b", {}, String(kw.learning_rate ?? "–"))),
        App.el("span", { class: "chip" }, "épocas ", App.el("b", {}, String(kw.epochs ?? EPOCAS_NOTEBOOK))),
        App.el("span", { class: "chip" }, "RMSE test ", App.el("b", {}, App.fmt(m.rmse, 1))),
        App.el("span", { class: "chip" }, "MAE test ", App.el("b", {}, App.fmt(m.mae, 1))),
        App.el("span", { class: "chip" }, "R² test ", App.el("b", {}, App.fmt(m.r2, 3))))));
    c.append(App.el("div", { id: "ann-migas", class: "migas tarjeta" }));
    c.append(App.el("div", { id: "ann-cuerpo", style: "display:flex;flex-direction:column;gap:12px" }));
    xai = App.xai.crear(c, { metodo: "Integrated Gradients", importancia: N.importancia,
      descripcion: "Integrated Gradients integra el gradiente de la red desde la instancia promedio hasta este estudiante; " +
        "es una aproximación numérica, por eso puede quedar una pequeña diferencia no atribuida.",
      notaImportancia: "Importancia global: media de |Integrated Gradients| sobre 150 estudiantes de test (no depende del estudiante elegido)." });
  }

  function ir(n) { nivel = n; pintar(); }

  function actualizar(ctx) {
    ctxActual = ctx;
    analisis = analizar(ctx.traza);
    analisis.ig = Object.fromEntries(ctx.traza.variables.map((f) => [f.var, f.aporte]));
    analisis.valor = Object.fromEntries(ctx.traza.variables.map((f) => [f.var, f.valor]));
    analisis.region = ctx.traza.region;
    pintar();
    xai.actualizar({ base: ctx.traza.pred_base ?? predBase, prediccion: ctx.prediccion ?? ctx.traza.prediccion,
      variables: [...ctx.traza.variables].sort((p, q) => Math.abs(q.aporte) - Math.abs(p.aporte)), etqBase: "Instancia promedio" });
  }

  function pintar() {
    if (!ctxActual) return;
    pintarMigas();
    const cuerpo = document.getElementById("ann-cuerpo");
    cuerpo.innerHTML = "";
    if (nivel.tipo === "red") vistaRed(cuerpo);
    else if (nivel.tipo === "grupo") vistaGrupo(cuerpo);
    else vistaNeurona(cuerpo);
  }

  function pintarMigas() {
    const m = document.getElementById("ann-migas");
    m.innerHTML = "";
    const items = [["Red completa", { tipo: "red" }]];
    if (nivel.tipo !== "red") {
      const g = nivel.tipo === "grupo" ? nivel.grupo : ocultas[nivel.capa].neuronas[nivel.neurona].grupo;
      items.push([nombreGrupo(nivel.capa, g), { tipo: "grupo", capa: nivel.capa, grupo: g }]);
    }
    if (nivel.tipo === "neurona") items.push([`Neurona ${nivel.neurona}`, nivel]);
    items.forEach(([txt, dest], k) => {
      if (k) m.append(App.el("span", { class: "sep" }, "›"));
      m.append(App.el("button", { disabled: k === items.length - 1, onclick: () => ir(dest) }, txt));
    });
    m.append(App.el("span", { class: "sutil", style: "margin-left:auto" },
      `Predicción ${App.fmt(analisis.pred, 1)} pts · instancia promedio ${App.fmt(predBase, 1)} pts`));
  }

  /* ---------- nivel 1: red completa ---------- */
  function vistaRed(cuerpo) {
    const rej = App.el("div", { class: "rejilla-2" });
    const izq = App.el("section", { class: "tarjeta" },
      App.el("div", { class: "fila-titulo" }, App.el("h2", {}, "Flujo de la inferencia"),
        App.el("span", { class: "sutil" }, "Grosor = peso × activación · entre capas: azul excita, rojo inhibe · a la salida: puntos que suma o resta")));
    const lienzo = App.el("div", { class: "lienzo", style: "height:660px;border:none" });
    izq.append(lienzo);
    const der = App.el("section", { class: "tarjeta" });
    rej.append(izq, der);
    cuerpo.append(rej);
    diagramaRed(lienzo);
    panelAtribuciones(der);
    cuerpo.append(panelRegiones());
  }

  function diagramaRed(lienzo) {
    const ancho = Math.max(lienzo.clientWidth, 720), alto = 660;
    const svg = d3.select(lienzo).append("svg").attr("viewBox", `0 0 ${ancho} ${alto}`);
    const fr = nOcultas === 1 ? [0.5] : d3.range(nOcultas).map((k) => 0.36 + (k * 0.36) / (nOcultas - 1));
    const xs = [170, ...fr.map((f) => 170 + f * (ancho - 220)), ancho - 50];
    const mt = 34;
    // columnas
    const ordenVars = [...variables].sort((a, b) => Math.abs(analisis.ig[b]) - Math.abs(analisis.ig[a]));
    const yVar = d3.scalePoint().domain(ordenVars).range([mt + 8, alto - 14]);
    const capasG = ocultas.map((o) => d3.scalePoint().domain(d3.range(o.grupos.length)).range([mt + 30, alto - 40]).padding(0.3));
    const yOut = (alto + mt) / 2;

    ["Entrada (por variable)", ...ocultas.map((o) => `${o.nombre} · ${o.n} neuronas`), "Salida"].forEach((t, k) =>
      svg.append("text").attr("x", xs[k]).attr("y", 16).attr("text-anchor", k === 0 ? "end" : "middle")
        .attr("class", "t2").style("font-size", "12px").style("font-weight", 600).text(t));

    const aristas = svg.append("g").attr("fill", "none");
    const link = d3.linkHorizontal();
    function dibujar(datos, escalaMax) {
      const w = d3.scaleLinear().domain([0, escalaMax || 1]).range([0.4, 12]).clamp(true);
      aristas.selectAll(null).data(datos).join("path")
        .attr("d", (d) => link({ source: d.s, target: d.t }))
        .attr("stroke", (d) => (d.v >= 0 ? "var(--pos)" : "var(--neg)"))
        .attr("stroke-width", (d) => w(Math.abs(d.v)))
        .attr("opacity", (d) => 0.25 + 0.55 * Math.min(1, Math.abs(d.v) / escalaMax))
        .on("mousemove", (ev, d) => App.tooltip.mostrar(ev, d.tip))
        .on("mouseleave", () => App.tooltip.ocultar());
    }
    const anchoG = 134, altoG = 44;
    // entrada → oculta 1 (solo los aportes más grandes, para que se lea)
    const e1 = [];
    variables.forEach((v, vi) => analisis.flujos[0][vi].forEach((val, g) => {
      e1.push({ s: [xs[0] + 6, yVar(v)], t: [xs[1] - anchoG / 2, capasG[0](g)], v: val,
        tip: `<b>${App.nombreVar(v)} → ${nombreGrupo(0, g)}</b><br>Aporte a la pre-activación: ${App.fmtSigno(val, 2)}` });
    }));
    e1.sort((a, b) => Math.abs(b.v) - Math.abs(a.v));
    const top1 = e1.slice(0, 30);
    dibujar(top1, d3.max(top1, (d) => Math.abs(d.v)));
    // oculta k → oculta k+1
    for (let li = 0; li < nOcultas - 1; li++) {
      const e = [];
      analisis.flujos[li + 1].forEach((fila, a) => fila.forEach((val, b) => e.push({
        s: [xs[li + 1] + anchoG / 2, capasG[li](a)], t: [xs[li + 2] - anchoG / 2, capasG[li + 1](b)], v: val,
        tip: `<b>${nombreGrupo(li, a)} → ${nombreGrupo(li + 1, b)}</b><br>Aporte a la pre-activación: ${App.fmtSigno(val, 2)}`,
      })));
      e.sort((p, q) => Math.abs(q.v) - Math.abs(p.v));
      const top = e.slice(0, 24);
      dibujar(top, d3.max(top, (d) => Math.abs(d.v)));
    }
    // última oculta → salida (en puntos)
    const eo = analisis.aporteSalida.map((val, g) => ({
      s: [xs[nOcultas] + anchoG / 2, capasG[nOcultas - 1](g)], t: [xs.at(-1) - 30, yOut], v: val,
      tip: `<b>${nombreGrupo(nOcultas - 1, g)} → salida</b><br>Aporte a la predicción: ${App.fmtSigno(val, 1)} pts`,
    }));
    dibujar(eo, d3.max(eo, (d) => Math.abs(d.v)));

    // nodos de entrada
    const ent = svg.append("g").selectAll("g").data(ordenVars).join("g")
      .attr("transform", (v) => `translate(${xs[0]},${yVar(v)})`);
    ent.append("circle").attr("r", 4).attr("fill", (v) => (analisis.ig[v] >= 0 ? "var(--pos)" : "var(--neg)"));
    ent.append("text").attr("x", -10).attr("dy", "0.35em").attr("text-anchor", "end").style("font-size", "11.5px")
      .text((v) => App.nombreVar(v));
    ent.on("mousemove", (ev, v) => App.tooltip.mostrar(ev,
      `<b>${App.nombreVar(v)}</b><br>Valor: ${analisis.valor[v]}<br>Atribución (IG): ${App.fmtSigno(analisis.ig[v], 1)} pts`))
      .on("mouseleave", () => App.tooltip.ocultar());

    // grupos
    ocultas.forEach((capa, li) => {
      const gs = svg.append("g").selectAll("g").data(capa.grupos).join("g")
        .attr("transform", (gr, g) => `translate(${xs[li + 1] - anchoG / 2},${capasG[li](g) - altoG / 2})`)
        .style("cursor", "pointer")
        .on("click", (ev, gr) => ir({ tipo: "grupo", capa: li, grupo: gr.id }))
        .on("mousemove", (ev, gr) => App.tooltip.mostrar(ev, tooltipGrupo(li, gr.id)))
        .on("mouseleave", () => App.tooltip.ocultar());
      gs.append("rect").attr("width", anchoG).attr("height", altoG).attr("rx", 8)
        .attr("fill", "var(--panel)").attr("stroke", "var(--borde)");
      gs.append("rect").attr("width", anchoG).attr("height", altoG).attr("rx", 8)
        .attr("fill", "var(--acento)").attr("opacity", (gr, g) => 0.08 + 0.6 * Math.min(1, analisis.grupos[li][g].intensidad));
      gs.append("text").attr("x", 8).attr("y", 16).style("font-size", "11.5px").style("font-weight", 600)
        .text((gr, g) => `${gr.inactivas ? "Inactivas" : "G" + (g + 1)} · ${analisis.grupos[li][g].activas}/${gr.neuronas.length} activas`);
      gs.append("text").attr("x", 8).attr("y", 33).attr("class", "t2").style("font-size", "10.5px")
        .text((gr) => recortar(resumenGrupo(gr), 24));
    });

    // salida
    const out = svg.append("g").attr("transform", `translate(${xs.at(-1)},${yOut})`);
    out.append("circle").attr("r", 30).attr("fill", App.colorPuntaje(analisis.pred)).attr("stroke", "var(--acento)").attr("stroke-width", 3);
    out.append("text").attr("text-anchor", "middle").attr("dy", "0.35em").style("font-weight", 700).style("font-size", "14px")
      .attr("fill", "#1f1d1a").text(App.fmt(analisis.pred));
    out.append("text").attr("text-anchor", "middle").attr("y", 48).attr("class", "t3").style("font-size", "11px").text("pts M1");
    // etiquetas de aporte a la salida
    svg.append("g").selectAll("text").data(eo.filter((d) => Math.abs(d.v) >= 0.5)).join("text")
      .attr("x", (d) => d.s[0] + 6).attr("y", (d) => d.s[1] - 6).style("font-size", "10.5px")
      .attr("fill", (d) => (d.v >= 0 ? "var(--pos)" : "var(--neg)"))
      .text((d) => `${App.fmtSigno(d.v)} pts`);
    svg.append("text").attr("x", xs.at(-1)).attr("y", yOut + 66).attr("text-anchor", "middle").attr("class", "t3").style("font-size", "10.5px")
      .text(`sesgo ${App.fmt(analisis.sesgoSalida)}`);
  }

  function recortar(t, n) { return t.length > n ? t.slice(0, n - 1) + "…" : t; }

  function tooltipGrupo(li, g) {
    const gr = ocultas[li].grupos[g], a = analisis.grupos[li][g];
    return `<b>${nombreGrupo(li, g)}</b> · ${gr.neuronas.length} neuronas<br>` +
      `Activas ahora: ${a.activas} · activación media ${App.fmt(a.media, 2)} (p95 en train ${App.fmt(gr.p95, 2)})<br>` +
      (gr.inactivas ? "" : `Se activa con: ${frase(gr.corr_vars)}<br>Correlación con la predicción: ${App.fmt(gr.corr_pred, 2)}`) +
      "<br><i>Clic para ver sus neuronas</i>";
  }

  function panelAtribuciones(der) {
    der.append(App.el("div", { class: "fila-titulo" }, App.el("h2", {}, "¿Qué variables movieron la predicción?")));
    der.append(App.el("p", { class: "sutil", style: "margin:0 0 8px" },
      `Integrated Gradients: parte desde la instancia promedio (${App.fmt(predBase, 1)} pts) y reparte la diferencia hasta ` +
      `la predicción (${App.fmt(analisis.pred, 1)} pts) entre las variables.`));
    const orden = [...variables].sort((a, b) => Math.abs(analisis.ig[b]) - Math.abs(analisis.ig[a]));
    der.append(barras(orden.map((v) => ({
      etq: App.nombreVar(v), v: analisis.ig[v],
      tip: `<b>${App.nombreVar(v)}</b><br>Valor: ${analisis.valor[v]}<br>${App.fmtSigno(analisis.ig[v], 1)} pts`,
    })), (v) => App.fmtSigno(v, 1)));
    const suma = Object.values(analisis.ig).reduce((s, v) => s + v, 0);
    der.append(App.el("p", { class: "nota-metodo" },
      `Suma de atribuciones ${App.fmtSigno(suma, 1)} pts; diferencia real ${App.fmtSigno(analisis.pred - predBase, 1)} pts ` +
      "(la diferencia es el error de integración numérica)."));
  }

  function barras(items, fmt, onclick) {
    const max = d3.max(items, (d) => Math.abs(d.v)) || 1;
    const cont = App.el("div", { class: "barras" });
    for (const it of items) {
      const pct = (Math.abs(it.v) / max) * 50;
      const b = App.el("span", { class: "b", style: `background:${it.v >= 0 ? "var(--pos)" : "var(--neg)"};` +
        (it.v >= 0 ? `left:50%;width:${pct}%` : `left:${50 - pct}%;width:${pct}%`) });
      const fila = App.el("div", { class: "barra-fila", style: onclick ? "cursor:pointer" : "" },
        App.el("span", { class: "etq", title: it.etq }, it.etq),
        App.el("span", { class: "barra-pista" }, App.el("span", { class: "eje" }), b),
        App.el("span", { class: "num" }, fmt(it.v)));
      if (it.tip) {
        fila.addEventListener("mousemove", (ev) => App.tooltip.mostrar(ev, it.tip));
        fila.addEventListener("mouseleave", () => App.tooltip.ocultar());
      }
      if (onclick) fila.addEventListener("click", () => { App.tooltip.ocultar(); onclick(it); });
      cont.append(fila);
    }
    return cont;
  }

  /* ---------- regiones del input ---------- */
  function tira(valores, capaIdx) {
    const t = App.el("div", { class: "tira", title: ocultas[capaIdx].nombre });
    valores.forEach((v, g) => {
      const p95 = ocultas[capaIdx].grupos[g].p95 || 1;
      t.append(App.el("span", { style: `background:var(--acento);opacity:${0.08 + 0.85 * Math.min(1, v / p95)}`,
        title: `${nombreGrupo(capaIdx, g)}: ${App.fmt(v, 2)}` }));
    });
    return t;
  }

  function panelRegiones() {
    const sec = App.el("section", { class: "tarjeta" });
    sec.append(App.el("div", { class: "fila-titulo" }, App.el("h2", {}, "Regiones del espacio de entrada"),
      App.el("span", { class: "sutil" }, `Árbol sustituto de ${S.regiones.length} hojas que imita a la red (R² = ${App.fmt(S.fidelidad_r2, 2)})`)));
    sec.append(App.el("p", { class: "sutil", style: "margin:0 0 8px" },
      "Cada región agrupa estudiantes que la red trata de forma parecida. Las franjas muestran la activación media de cada grupo " +
      "de neuronas (arriba la 1ª capa oculta, abajo la 2ª). Haz clic en una región para saltar a un estudiante de ella."));
    const actual = App.el("div", { style: "display:flex;gap:12px;align-items:center;margin-bottom:10px;flex-wrap:wrap" },
      App.el("b", {}, "Esta instancia:"),
      App.el("div", { style: "width:220px;display:flex;flex-direction:column;gap:3px" },
        ...analisis.grupos.map((gs, li) => tira(gs.map((g) => g.media), li))));
    sec.append(actual);
    const rej = App.el("div", { class: "regiones" });
    const regs = [...S.regiones].sort((a, b) => a.pred_media - b.pred_media);
    regs.forEach((r) => {
      const esta = r.nodo === analisis.region;
      const inst = r.instancias || [];
      const card = App.el("div", { class: "region" + (esta ? " actual" : ""), title: inst.length ? "Ir a un estudiante de esta región" : "" },
        App.el("div", { class: "cifras" },
          App.el("b", {}, App.el("span", { style: `display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;background:${App.colorPuntaje(r.pred_media)}` }), `≈ ${App.fmt(r.pred_media)} pts`),
          App.el("span", { class: "sutil" }, `${App.fmt(r.n)} est. · real ${App.fmt(r.y_media)}`)),
        App.el("div", { class: "conds" }, r.condiciones.join(" · ")),
        ...r.grupos.map((gs, li) => tira(gs, li)),
        esta ? App.el("span", { class: "sutil", style: "color:var(--acento)" }, "La instancia está aquí") : null);
      card.addEventListener("click", () => {
        if (!inst.length) return;
        const otras = inst.filter((k) => k !== App.estado.idx);
        App.irAInstancia((otras.length ? otras : inst)[Math.floor(Math.random() * (otras.length || inst.length))]);
      });
      rej.append(card);
    });
    sec.append(rej);
    return sec;
  }

  /* ---------- nivel 2: grupo de neuronas ---------- */
  function vistaGrupo(cuerpo) {
    const li = nivel.capa, g = nivel.grupo;
    const capa = ocultas[li], gr = capa.grupos[g], a = analisis.f.act[li];
    // navegación entre grupos de la misma capa (y de la otra capa)
    const nav = App.el("section", { class: "tarjeta" },
      App.el("div", { class: "fila-titulo" }, App.el("h2", {}, "Moverse a otro grupo")));
    ocultas.forEach((c, k) => {
      const fila = App.el("div", { class: "lista-nav", style: "margin-bottom:6px" }, App.el("span", { class: "sutil", style: "width:70px" }, c.nombre));
      c.grupos.forEach((x, j) => fila.append(App.el("button", {
        class: k === li && j === g ? "activo" : "", onclick: () => ir({ tipo: "grupo", capa: k, grupo: j }),
        title: resumenGrupo(x),
      }, `${x.inactivas ? "Inactivas" : "G" + (j + 1)}`)));
      nav.append(fila);
    });
    cuerpo.append(nav);

    const rej = App.el("div", { class: "rejilla-2" });
    const izq = App.el("section", { class: "tarjeta" });
    izq.append(App.el("h3", {}, `${capa.nombre} · ${gr.inactivas ? "neuronas casi inactivas" : "Grupo " + (g + 1)}`));
    izq.append(App.el("p", { class: "sutil", style: "margin:0 0 6px" }, gr.inactivas
      ? "Estas neuronas casi nunca se activan en entrenamiento (ReLU \"muertas\"): no aportan a la predicción."
      : `En entrenamiento, este grupo se activa más cuando: ${frase(gr.corr_vars)}. Correlación de su activación media con la predicción: ${App.fmt(gr.corr_pred, 2)}.`));
    izq.append(App.el("div", { class: "fila-titulo", style: "margin-top:10px" }, App.el("h2", {}, "Activación de cada neurona"),
      App.el("span", { class: "sutil" }, "Barra = activación / máximo en train · marca = media en train · clic para abrir")));
    const lienzo = App.el("div", { class: "lienzo", style: "height:260px;border:none" });
    izq.append(lienzo);
    graficoNeuronas(lienzo, li, gr.neuronas, a);
    rej.append(izq);

    const der = App.el("section", { class: "tarjeta" });
    if (li === 0) {
      der.append(App.el("div", { class: "fila-titulo" }, App.el("h2", {}, "Qué entra al grupo")));
      der.append(App.el("p", { class: "sutil", style: "margin:0 0 6px" }, "Suma de peso × valor hacia las neuronas del grupo (positivo = la enciende, negativo = la apaga)."));
      const items = variables.map((v, vi) => ({ etq: App.nombreVar(v), v: analisis.flujos[0][vi][g] }))
        .filter((d) => Math.abs(d.v) > 1e-9).sort((p, q) => Math.abs(q.v) - Math.abs(p.v)).slice(0, 14);
      der.append(barras(items, (v) => App.fmtSigno(v, 2)));
    } else {
      der.append(App.el("div", { class: "fila-titulo" }, App.el("h2", {}, "Qué entra al grupo")));
      const items = ocultas[li - 1].grupos.map((x, k) => ({ etq: nombreGrupo(li - 1, k), v: analisis.flujos[li][k][g], k }))
        .sort((p, q) => Math.abs(q.v) - Math.abs(p.v));
      der.append(barras(items, (v) => App.fmtSigno(v, 2), (it) => ir({ tipo: "grupo", capa: li - 1, grupo: it.k })));
    }
    der.append(App.el("div", { class: "fila-titulo", style: "margin-top:14px" }, App.el("h2", {}, "Qué sale del grupo")));
    if (li < nOcultas - 1) {
      const items = ocultas[li + 1].grupos.map((x, k) => ({ etq: nombreGrupo(li + 1, k), v: analisis.flujos[li + 1][g][k], k }))
        .sort((p, q) => Math.abs(q.v) - Math.abs(p.v));
      der.append(barras(items, (v) => App.fmtSigno(v, 2), (it) => ir({ tipo: "grupo", capa: li + 1, grupo: it.k })));
    } else {
      der.append(App.el("p", {}, `Aporte directo a la predicción: `,
        App.el("b", { style: `color:${analisis.aporteSalida[g] >= 0 ? "var(--pos)" : "var(--neg)"}` }, `${App.fmtSigno(analisis.aporteSalida[g], 1)} pts`)));
    }
    rej.append(der);
    cuerpo.append(rej);
  }

  function graficoNeuronas(lienzo, li, ids, a) {
    const ancho = Math.max(lienzo.clientWidth, 400), alto = 260, m = { t: 10, r: 10, b: 30, l: 34 };
    const svg = d3.select(lienzo).append("svg").attr("viewBox", `0 0 ${ancho} ${alto}`);
    const x = d3.scaleBand().domain(ids).range([m.l, ancho - m.r]).padding(0.18);
    const y = d3.scaleLinear().domain([0, 1.2]).range([alto - m.b, m.t]);
    const info = (j) => ocultas[li].neuronas[j];
    svg.append("g").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(4).tickFormat(d3.format(".0%")))
      .call((s) => s.selectAll("text").attr("class", "t3")).call((s) => s.selectAll("line,path").attr("stroke", "var(--borde)"));
    const g = svg.append("g").selectAll("g").data(ids).join("g").style("cursor", "pointer")
      .on("click", (ev, j) => ir({ tipo: "neurona", capa: li, neurona: j }))
      .on("mousemove", (ev, j) => App.tooltip.mostrar(ev, `<b>Neurona ${j}</b><br>Activación ${App.fmt(a[j], 3)} (máx. train ${App.fmt(info(j).max, 2)})<br>` +
        `Activa en ${App.fmt(info(j).activa * 100)}% del train<br>Se activa con: ${frase(info(j).corr_vars.slice(0, 2))}`))
      .on("mouseleave", () => App.tooltip.ocultar());
    g.append("rect").attr("x", (j) => x(j)).attr("width", x.bandwidth()).attr("y", m.t).attr("height", alto - m.b - m.t).attr("fill", "transparent");
    g.append("rect").attr("x", (j) => x(j)).attr("width", x.bandwidth())
      .attr("y", (j) => y(Math.min(1.2, a[j] / info(j).max))).attr("height", (j) => y(0) - y(Math.min(1.2, a[j] / info(j).max)))
      .attr("rx", 2).attr("fill", (j) => (a[j] > 0 ? "var(--acento)" : "var(--nodo)"));
    g.append("line").attr("x1", (j) => x(j) - 1).attr("x2", (j) => x(j) + x.bandwidth() + 1)
      .attr("y1", (j) => y(info(j).media / info(j).max)).attr("y2", (j) => y(info(j).media / info(j).max))
      .attr("stroke", "var(--texto)").attr("stroke-width", 1.5);
    g.append("text").attr("x", (j) => x(j) + x.bandwidth() / 2).attr("y", alto - m.b + 14).attr("text-anchor", "middle")
      .attr("class", "t3").style("font-size", ids.length > 20 ? "8.5px" : "10px").text((j) => j);
  }

  /* ---------- nivel 3: neurona ---------- */
  function vistaNeurona(cuerpo) {
    const li = nivel.capa, j = nivel.neurona, info = ocultas[li].neuronas[j];
    const gr = ocultas[li].grupos[info.grupo];
    const z = analisis.f.pre[li][j], a = analisis.f.act[li][j];
    const pos = gr.neuronas.indexOf(j);
    const nav = App.el("div", { class: "lista-nav" },
      App.el("button", { onclick: () => ir({ tipo: "neurona", capa: li, neurona: gr.neuronas[(pos - 1 + gr.neuronas.length) % gr.neuronas.length] }) }, "‹ Neurona anterior del grupo"),
      App.el("button", { onclick: () => ir({ tipo: "neurona", capa: li, neurona: gr.neuronas[(pos + 1) % gr.neuronas.length] }) }, "Siguiente ›"));

    const rej = App.el("div", { class: "rejilla-2" });
    const izq = App.el("section", { class: "tarjeta" });
    izq.append(App.el("div", { class: "fila-titulo" }, App.el("h3", {}, `${ocultas[li].nombre} · neurona ${j}`), nav));
    izq.append(App.el("p", { style: "margin:4px 0" },
      App.el("span", { class: "mono" }, `z = Σ wᵢ·xᵢ + b = ${App.fmt(z, 3)}   →   ReLU(z) = ${App.fmt(a, 3)}`),
      App.el("span", { class: "sutil" }, a > 0 ? "  (activa)" : "  (apagada: z ≤ 0)")));
    izq.append(App.el("p", { class: "sutil", style: "margin:0 0 8px" },
      `Activa en ${App.fmt(info.activa * 100)}% de los estudiantes de entrenamiento. Se activa con: ${frase(info.corr_vars)}. ` +
      `Correlación con la predicción: ${App.fmt(info.corr_pred, 2)}.`));
    izq.append(App.el("div", { class: "fila-titulo" }, App.el("h2", {}, "Distribución de la activación en train")));
    const lienzo = App.el("div", { class: "lienzo", style: "height:200px;border:none" });
    izq.append(lienzo);
    histograma(lienzo, info, a);
    rej.append(izq);

    // entradas que más aportan a z
    const der = App.el("section", { class: "tarjeta" });
    der.append(App.el("div", { class: "fila-titulo" }, App.el("h2", {}, "Qué la activa (peso × entrada)")));
    const W = capas[li].W[j];
    let items;
    if (li === 0) {
      items = W.map((w, i) => ({ etq: nombreColumna(i), v: w * ctxActual.traza.x[i],
        tip: `<b>${nombreColumna(i)}</b><br>peso ${App.fmt(w, 3)} × entrada ${App.fmt(ctxActual.traza.x[i], 3)}` }));
    } else {
      const prev = analisis.f.act[li - 1];
      items = W.map((w, i) => ({ etq: `O${li} · n${i} (G${ocultas[li - 1].neuronas[i].grupo + 1})`, v: w * prev[i], i,
        tip: `peso ${App.fmt(w, 3)} × activación ${App.fmt(prev[i], 3)}<br><i>Clic para ir a esa neurona</i>` }));
    }
    items = items.filter((d) => d.v !== 0).sort((p, q) => Math.abs(q.v) - Math.abs(p.v)).slice(0, 14);
    items.push({ etq: "sesgo (b)", v: capas[li].b[j] });
    der.append(barras(items, (v) => App.fmtSigno(v, 3), li > 0 ? (it) => it.i != null && ir({ tipo: "neurona", capa: li - 1, neurona: it.i }) : null));
    der.append(App.el("p", { class: "nota-metodo" }, "Entradas ya preprocesadas (estandarizadas, one-hot y target encoding)."));

    der.append(App.el("div", { class: "fila-titulo", style: "margin-top:14px" }, App.el("h2", {}, "A dónde va")));
    if (li < nOcultas - 1) {
      const Wn = capas[li + 1].W;
      const sal = Wn.map((fila, k) => ({ etq: `O${li + 2} · n${k} (G${ocultas[li + 1].neuronas[k].grupo + 1})`, v: fila[j] * a, k,
        tip: `peso ${App.fmt(fila[j], 3)} × activación ${App.fmt(a, 3)}<br><i>Clic para ir a esa neurona</i>` }))
        .filter((d) => d.v !== 0).sort((p, q) => Math.abs(q.v) - Math.abs(p.v)).slice(0, 10);
      der.append(sal.length ? barras(sal, (v) => App.fmtSigno(v, 3), (it) => ir({ tipo: "neurona", capa: li + 1, neurona: it.k }))
        : App.el("p", { class: "sutil" }, "Está apagada: no envía nada a la capa siguiente."));
    } else {
      const v = capas[nOcultas].W[0][j] * a * N.y_escala;
      der.append(App.el("p", {}, "Aporte directo a la predicción: ",
        App.el("b", { style: `color:${v >= 0 ? "var(--pos)" : "var(--neg)"}` }, `${App.fmtSigno(v, 2)} pts`),
        App.el("span", { class: "sutil" }, ` (peso de salida ${App.fmt(capas[nOcultas].W[0][j], 3)})`)));
    }
    rej.append(der);
    cuerpo.append(rej);
  }

  function histograma(lienzo, info, actual) {
    const ancho = Math.max(lienzo.clientWidth, 360), alto = 200, m = { t: 8, r: 12, b: 26, l: 12 };
    const svg = d3.select(lienzo).append("svg").attr("viewBox", `0 0 ${ancho} ${alto}`);
    const n = info.hist.length;
    const x = d3.scaleLinear().domain([0, info.max]).range([m.l, ancho - m.r]);
    const y = d3.scaleSqrt().domain([0, d3.max(info.hist)]).range([alto - m.b, m.t]);
    const bw = (ancho - m.l - m.r) / n;
    svg.append("g").selectAll("rect").data(info.hist).join("rect")
      .attr("x", (d, i) => m.l + i * bw + 1).attr("width", bw - 2).attr("y", (d) => y(d)).attr("height", (d) => y(0) - y(d))
      .attr("fill", "var(--nodo)").attr("rx", 2);
    svg.append("g").attr("transform", `translate(0,${alto - m.b})`).call(d3.axisBottom(x).ticks(6))
      .call((s) => s.selectAll("text").attr("class", "t3")).call((s) => s.selectAll("line,path").attr("stroke", "var(--borde)"));
    const xa = x(Math.min(actual, info.max));
    svg.append("line").attr("x1", xa).attr("x2", xa).attr("y1", m.t).attr("y2", alto - m.b).attr("stroke", "var(--acento)").attr("stroke-width", 2.5);
    svg.append("text").attr("x", xa + (xa > ancho * 0.7 ? -6 : 6)).attr("y", m.t + 12).attr("text-anchor", xa > ancho * 0.7 ? "end" : "start")
      .attr("fill", "var(--acento)").style("font-size", "11px").style("font-weight", 600).text(`esta instancia: ${App.fmt(actual, 2)}`);
    svg.append("text").attr("x", ancho - m.r).attr("y", m.t + 28).attr("text-anchor", "end").attr("class", "t3").style("font-size", "10px")
      .text("eje vertical en escala raíz");
  }

  App.vista("ann", { montar: (c, est) => { configurar(est); nivel = { tipo: "red" }; montar(c); }, actualizar: (resp) => actualizar(resp) });
})();
