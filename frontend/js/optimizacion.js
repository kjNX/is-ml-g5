/* Página "Métodos de optimización": cómo cada sampler de Optuna (Grid, TPE, NSGA-II) buscó los hiperparámetros
 * de cada modelo, trial a trial. Datos: GET /api/optimizacion y GET /api/optimizacion/<modelo>?sampler=<id>.
 */
(function () {
  "use strict";
  const el = (...a) => App.el(...a);
  const Opt = { indice: null, datos: null, t: 0, reproduciendo: null, cache: {} };
  App.Optimizacion = Opt;

  const selSampler = () => document.getElementById("opt-sampler");
  const selModelo = () => document.getElementById("opt-modelo");
  const vista = () => document.getElementById("vista-opt");

  function guardar(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* sin almacenamiento */ } }
  function leer(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }

  Opt.mostrar = async function () {
    if (Opt.indice) return;
    vista().innerHTML = "";
    vista().append(el("p", { class: "sutil" }, "Cargando resultados de la optimización…"));
    try {
      Opt.indice = await App.pedir("/optimizacion");
    } catch (e) {
      vista().innerHTML = "";
      App.error(`No se pudo cargar la optimización desde la API (${App.api}): ${e.message}`);
      return;
    }
    const ss = selSampler(), sm = selModelo();
    for (const s of Opt.indice.samplers) ss.append(el("option", { value: s.id, title: s.nombre }, s.id === "Grid" ? "Grid (búsqueda en grilla)" : s.id));
    for (const m of Opt.indice.modelos) sm.append(el("option", { value: m.id }, m.nombre));
    const s0 = leer("paes-opt-sampler"), m0 = leer("paes-opt-modelo");
    if (Opt.indice.samplers.some((s) => s.id === s0)) ss.value = s0;
    sm.value = Opt.indice.modelos.some((m) => m.id === m0) ? m0
      : (Opt.indice.modelos.find((m) => m.id === "random_forest") || Opt.indice.modelos[0]).id;
    ss.addEventListener("change", cargar);
    sm.addEventListener("change", cargar);
    document.getElementById("opt-cv").textContent = `Cada trial se evalúa con ${Opt.indice.cv}. ` +
      `TPE y NSGA-II usan el ${App.fmt(Opt.indice.fraccion_presupuesto * 100)} % de los trials de la grilla.`;
    cargar();
  };

  async function cargar() {
    const sampler = selSampler().value, modelo = selModelo().value;
    guardar("paes-opt-sampler", sampler); guardar("paes-opt-modelo", modelo);
    parar();
    const clave = modelo + "|" + sampler;
    try {
      if (!Opt.cache[clave]) Opt.cache[clave] = App.pedir(`/optimizacion/${encodeURIComponent(modelo)}?sampler=${encodeURIComponent(sampler)}`);
      const d = await Opt.cache[clave];
      if (selSampler().value !== sampler || selModelo().value !== modelo) return;
      App.error(null);
      Opt.datos = d;
      Opt.t = d.trials.length - 1;
      montar(d);
      pintarComparacion(d);
      irA(Opt.t);
    } catch (e) {
      delete Opt.cache[clave];
      App.error(`No se pudo cargar ${modelo} con ${sampler}: ${e.message}`);
    }
  }

  /* ---------- barra lateral: los tres samplers en el modelo elegido ---------- */
  function pintarComparacion(d) {
    const c = document.getElementById("opt-comparacion");
    c.innerHTML = "";
    const mejor = d3.min(d.comparacion, (r) => r.rmse_cv);
    const tab = el("div", { class: "tabla-opt" });
    tab.append(el("div", { class: "cab" }, el("span", {}, "Optimizador"), el("span", {}, "trials"), el("span", {}, "RMSE CV"), el("span", {}, "tiempo")));
    for (const r of d.comparacion) {
      const fila = el("button", { class: "fila" + (r.sampler === d.sampler.id ? " actual" : ""), title: `Ver ${r.sampler}`,
        onclick: () => { selSampler().value = r.sampler; cargar(); } },
        el("span", {}, r.sampler, r.elegido ? el("span", { class: "marca-elegido", title: "Su óptimo se usó para el modelo final" }, " ✓ final") : null),
        el("span", {}, `${r.trials}/${r.combinaciones_grilla}`),
        el("span", { style: r.rmse_cv - mejor < 1e-9 ? "font-weight:600" : "" }, App.fmt(r.rmse_cv, 2)),
        el("span", {}, App.fmt(r.tiempo_busqueda_s, 1) + " s"));
      tab.append(fila);
    }
    c.append(tab);
    c.append(el("p", { class: "sutil", style: "margin:8px 0 0" },
      "trials = evaluados / combinaciones de la grilla. Para el modelo final se usa el sampler de menor RMSE " +
      "(si empatan, el más rápido)."));
  }

  /* ---------- vista principal ---------- */
  let dom = {};
  function montar(d) {
    const v = vista();
    v.innerHTML = "";
    const s = d.sampler, r = d.resumen || {};
    const chips = [["Trials", r.trials], ["Evaluaciones únicas", r.evaluaciones_unicas], ["Combinaciones de la grilla", r.combinaciones_grilla],
      ["Mejor RMSE CV", App.fmt(r.rmse_cv, 2)], ["R² CV", App.fmt(r.r2_cv, 3)], ["Tiempo de búsqueda", App.fmt(r.tiempo_busqueda_s, 1) + " s"]];
    if (s.id !== "Grid") chips.push([s.id === "TPE" ? "Trials aleatorios iniciales" : "Tamaño de la población", s.n_inicial]);
    v.append(el("section", { class: "tarjeta cabecera-modelo" },
      el("div", {},
        el("h3", {}, `${s.nombre} en ${d.modelo.nombre}`),
        el("p", { class: "mono sutil", style: "margin:0 0 4px" }, s.clase),
        el("p", {}, s.resumen),
        el("p", { class: "sutil", style: "margin-top:4px" }, "Objetivo: " + s.objetivo + ".")),
      el("div", { class: "chips" }, chips.map(([k, x]) => el("span", { class: "chip" }, k + " ", el("b", {}, String(x)))),
        r.elegido ? el("span", { class: "chip chip-acento" }, "Elegido para el modelo final") : null)));

    // mejores hiperparámetros
    const bp = r.best_params || {};
    v.append(el("section", { class: "tarjeta" },
      el("div", { class: "fila-titulo" }, el("h2", {}, "Mejores hiperparámetros encontrados"),
        el("span", { class: "sutil" }, s.id === "NSGA-II" ? "Punto del frente de Pareto con menor RMSE" : "Trial de menor RMSE")),
      el("div", { class: "chips" }, Object.entries(bp).map(([k, x]) => el("span", { class: "chip" }, k + " = ", el("b", {}, fmtValor(x)))))));

    // algoritmo
    dom.pasos = el("ol", { class: "pasos-algoritmo" }, s.pasos.map((p, i) => el("li", { "data-i": i }, p)));
    v.append(el("section", { class: "tarjeta" }, el("div", { class: "fila-titulo" }, el("h2", {}, "Cómo funciona el algoritmo"),
      el("span", { class: "sutil" }, "Se resalta el paso que corresponde al trial elegido abajo")), dom.pasos));

    // reproductor
    const n = d.trials.length;
    dom.rango = el("input", { type: "range", min: 1, max: n, step: 1, value: n, "aria-label": "Trial" });
    dom.rango.addEventListener("input", () => { parar(); irA(Number(dom.rango.value) - 1); });
    dom.play = el("button", { onclick: () => (Opt.reproduciendo ? parar() : reproducir()) }, "▶ Reproducir");
    dom.etq = el("span", { class: "mono", style: "min-width:120px" });
    const repro = el("section", { class: "tarjeta" },
      el("div", { class: "fila-titulo" }, el("h2", {}, "La búsqueda, trial a trial"),
        el("div", { class: "herramientas reproductor" }, dom.play,
          el("button", { onclick: () => { parar(); irA(Opt.t - 1); }, "aria-label": "Trial anterior" }, "‹"),
          dom.rango,
          el("button", { onclick: () => { parar(); irA(Opt.t + 1); }, "aria-label": "Trial siguiente" }, "›"), dom.etq)));
    const rej = el("div", { class: "rejilla-2b" });
    dom.grafico = el("div", { class: "lienzo", style: "height:320px;border:none" });
    dom.notaGrafico = el("p", { class: "nota-metodo" });
    dom.detalle = el("div", { class: "detalle-trial" });
    rej.append(el("div", {}, dom.grafico, dom.notaGrafico), dom.detalle);
    repro.append(rej);
    v.append(repro);

    // espacio de búsqueda
    dom.espacio = el("div", { class: "combos" });
    dom.notaEspacio = el("p", { class: "nota-metodo" });
    v.append(el("section", { class: "tarjeta" }, el("div", { class: "fila-titulo" }, el("h2", {}, "Espacio de búsqueda"),
      el("span", { class: "sutil" }, `${d.combinaciones.length} combinaciones · ${Object.keys(d.espacio).map((k) => `${k} (${d.espacio[k].length})`).join(" × ")}`)),
      dom.espacio, dom.notaEspacio));

    // historial
    dom.tabla = el("div", { class: "tabla-trials" });
    v.append(el("section", { class: "tarjeta" }, el("div", { class: "fila-titulo" }, el("h2", {}, "Historial de trials"),
      el("span", { class: "sutil" }, "Hasta el trial elegido")), dom.tabla));

    // escala de color común (RMSE: menor = mejor), recortando valores extremos
    const todos = d.trials.map((t) => t.rmse).concat(d.combinaciones.map((c) => c._rmse_grilla).filter((x) => x != null));
    const lo = d3.min(todos), hi = Math.min(d3.max(todos), d3.quantile(todos.slice().sort(d3.ascending), 0.9) + 0.5);
    Opt.color = d3.scaleSequential(d3.interpolateRgbBasis(["#2f6fb3", "#9cc0e0", "#efe6d6", "#e8a27d", "#c4453c"]))
      .domain([lo, hi > lo ? hi : lo + 1]).clamp(true);
  }

  function fmtValor(x) {
    if (x == null) return "None";
    if (typeof x === "number") return Math.abs(x) < 0.01 && x !== 0 ? x.toExponential(0) : String(x);
    return String(x);
  }
  const textoParams = (p) => Object.entries(p).map(([k, x]) => `${k}=${fmtValor(x)}`).join(", ");

  /* ---------- reproducción ---------- */
  function reproducir() {
    const n = Opt.datos.trials.length;
    if (Opt.t >= n - 1) irA(0);
    dom.play.textContent = "⏸ Pausa";
    Opt.reproduciendo = setInterval(() => {
      if (Opt.t >= Opt.datos.trials.length - 1) return parar();
      irA(Opt.t + 1);
    }, 1100);
  }
  function parar() {
    clearInterval(Opt.reproduciendo);
    Opt.reproduciendo = null;
    if (dom.play) dom.play.textContent = "▶ Reproducir";
  }

  function irA(t) {
    const d = Opt.datos, n = d.trials.length;
    Opt.t = Math.max(0, Math.min(n - 1, t));
    dom.rango.value = Opt.t + 1;
    dom.etq.textContent = `trial ${Opt.t + 1} de ${n}`;
    const tr = d.trials[Opt.t];
    marcarPaso(d, tr);
    if (d.sampler.id === "NSGA-II") graficoPareto(d); else graficoConvergencia(d);
    detalle(d, tr);
    espacio(d);
    tabla(d);
  }

  function marcarPaso(d, tr) {
    let activos = [];
    const ultimo = Opt.t === d.trials.length - 1;
    if (d.sampler.id === "Grid") activos = ultimo ? [2, 3, 4] : Opt.t === 0 ? [0, 1, 2] : [2, 3];
    else if (d.sampler.id === "TPE") activos = tr.tpe && tr.tpe.fase === "tpe" ? [1, 2, 3, 4] : [0];
    else activos = tr.generacion === 0 ? [0] : [1, 2, 3, 4];
    dom.pasos.querySelectorAll("li").forEach((li) => li.classList.toggle("activo", activos.includes(Number(li.dataset.i))));
  }

  /* Grid y TPE: RMSE de cada trial y mejor RMSE acumulado */
  function graficoConvergencia(d) {
    const cont = dom.grafico;
    cont.innerHTML = "";
    const ancho = Math.max(cont.clientWidth, 380), alto = 320, m = { l: 52, r: 14, t: 14, b: 34 };
    const svg = d3.select(cont).append("svg").attr("viewBox", `0 0 ${ancho} ${alto}`);
    const trs = d.trials;
    const x = d3.scaleLinear().domain([0.5, trs.length + 0.5]).range([m.l, ancho - m.r]);
    const ys = trs.map((t) => t.rmse);
    const [ylo, yhi] = Opt.color.domain();
    const y = d3.scaleLinear().domain([Math.min(ylo, d3.min(ys)) - 0.3, yhi + 0.3]).nice().range([alto - m.b, m.t]);
    eje(svg, d3.axisBottom(x).ticks(Math.min(trs.length, 10)).tickFormat(d3.format("d")), `translate(0,${alto - m.b})`);
    eje(svg, d3.axisLeft(y).ticks(5).tickFormat((v) => App.fmt(v, 1)), `translate(${m.l},0)`);
    rotulo(svg, ancho / 2, alto - 4, "trial", "middle");
    rotulo(svg, 12, m.t + (alto - m.t - m.b) / 2, "RMSE CV (pts)", "middle", -90);
    if (d.sampler.id === "TPE" && d.sampler.n_inicial) {
      const xi = x(d.sampler.n_inicial + 0.5);
      svg.append("rect").attr("x", m.l).attr("y", m.t).attr("width", xi - m.l).attr("height", alto - m.t - m.b).attr("fill", "var(--panel-2)");
      svg.append("text").attr("x", (m.l + xi) / 2).attr("y", m.t + 12).attr("text-anchor", "middle").attr("class", "t3").style("font-size", "11px").text("al azar");
      svg.append("text").attr("x", xi + 6).attr("y", m.t + 12).attr("class", "t3").style("font-size", "11px").text("guiado por TPE →");
    }
    const hasta = trs.slice(0, Opt.t + 1);
    const yc = (v) => y(Math.min(v, y.domain()[1]));
    svg.append("path").datum(hasta).attr("fill", "none").attr("stroke", "var(--acento)").attr("stroke-width", 2)
      .attr("d", d3.line().curve(d3.curveStepAfter).x((t, i) => x(i + 1)).y((t) => yc(t.mejor_rmse)));
    svg.append("g").selectAll("circle").data(trs).join("circle")
      .attr("cx", (t, i) => x(i + 1)).attr("cy", (t) => yc(t.rmse)).attr("r", (t, i) => (i === Opt.t ? 7 : 4.5))
      .attr("fill", (t, i) => (i > Opt.t ? "none" : t.repetido ? "var(--panel)" : Opt.color(t.rmse)))
      .attr("stroke", (t, i) => (i === Opt.t ? "var(--acento)" : i > Opt.t ? "var(--borde)" : t.repetido ? "var(--texto-3)" : "var(--panel)"))
      .attr("stroke-width", (t, i) => (i === Opt.t ? 2.5 : 1)).style("cursor", "pointer")
      .on("click", (ev, t) => { parar(); irA(trs.indexOf(t)); })
      .on("mousemove", (ev, t) => App.tooltip.mostrar(ev, tipTrial(t))).on("mouseleave", () => App.tooltip.ocultar());
    dom.notaGrafico.textContent = "Puntos: RMSE de cada trial (hueco = combinación repetida, no se reentrena) · línea: mejor RMSE hasta ese trial. " +
      "Valores muy altos se recortan al borde superior.";
  }

  /* NSGA-II: RMSE vs tiempo, color = generación, frente de Pareto acumulado */
  function graficoPareto(d) {
    const cont = dom.grafico;
    cont.innerHTML = "";
    const ancho = Math.max(cont.clientWidth, 380), alto = 320, m = { l: 52, r: 14, t: 14, b: 34 };
    const svg = d3.select(cont).append("svg").attr("viewBox", `0 0 ${ancho} ${alto}`);
    const trs = d.trials, tr = trs[Opt.t];
    const x = d3.scaleLinear().domain(d3.extent(trs, (t) => t.fit_s)).nice().range([m.l, ancho - m.r]);
    const [ylo, yhi] = Opt.color.domain();
    const y = d3.scaleLinear().domain([Math.min(ylo, d3.min(trs, (t) => t.rmse)) - 0.3, yhi + 0.3]).nice().range([alto - m.b, m.t]);
    const yc = (v) => y(Math.min(v, y.domain()[1]));
    eje(svg, d3.axisBottom(x).ticks(6).tickFormat((v) => App.fmt(v, 2)), `translate(0,${alto - m.b})`);
    eje(svg, d3.axisLeft(y).ticks(5).tickFormat((v) => App.fmt(v, 1)), `translate(${m.l},0)`);
    rotulo(svg, ancho / 2, alto - 4, "tiempo de entrenamiento por fold (s)", "middle");
    rotulo(svg, 12, m.t + (alto - m.t - m.b) / 2, "RMSE CV (pts)", "middle", -90);
    const gens = d3.max(trs, (t) => t.generacion) || 0;
    const colGen = d3.scaleSequential(d3.interpolateRgb("#c9c5bc", "#2f6fb3")).domain([0, Math.max(1, gens)]);
    const pareto = trs.filter((t) => tr.pareto_hasta.includes(t.n)).sort((a, b) => a.fit_s - b.fit_s);
    svg.append("path").datum(pareto).attr("fill", "none").attr("stroke", "var(--acento)").attr("stroke-width", 2).attr("stroke-dasharray", "5 3")
      .attr("d", d3.line().curve(d3.curveStepAfter).x((t) => x(t.fit_s)).y((t) => yc(t.rmse)));
    svg.append("g").selectAll("circle").data(trs).join("circle")
      .attr("cx", (t) => x(t.fit_s)).attr("cy", (t) => yc(t.rmse))
      .attr("r", (t, i) => (i === Opt.t ? 8 : tr.pareto_hasta.includes(t.n) && i <= Opt.t ? 6 : 4.5))
      .attr("fill", (t, i) => (i > Opt.t ? "none" : colGen(t.generacion)))
      .attr("stroke", (t, i) => (i === Opt.t ? "var(--acento)" : i > Opt.t ? "var(--borde)" : tr.pareto_hasta.includes(t.n) ? "var(--acento)" : "var(--panel)"))
      .attr("stroke-width", (t, i) => (i === Opt.t ? 3 : 1.5)).style("cursor", "pointer")
      .on("click", (ev, t) => { parar(); irA(trs.indexOf(t)); })
      .on("mousemove", (ev, t) => App.tooltip.mostrar(ev, tipTrial(t))).on("mouseleave", () => App.tooltip.ocultar());
    // leyenda de generaciones
    const lg = svg.append("g").attr("transform", `translate(${ancho - m.r - 8},${m.t + 4})`);
    d3.range(gens + 1).forEach((g) => {
      lg.append("circle").attr("cx", -(gens - g) * 16).attr("cy", 0).attr("r", 5).attr("fill", colGen(g));
      lg.append("text").attr("x", -(gens - g) * 16).attr("y", 18).attr("text-anchor", "middle").attr("class", "t3").style("font-size", "10px").text(g);
    });
    lg.append("text").attr("x", -gens * 16 - 10).attr("y", 4).attr("text-anchor", "end").attr("class", "t3").style("font-size", "11px").text("generación");
    dom.notaGrafico.textContent = "Cada punto es un trial, coloreado por generación (gris = primera). Línea punteada: frente de Pareto con lo evaluado " +
      "hasta este trial (nadie lo supera en RMSE y en tiempo a la vez). Puntos con borde naranjo: están en ese frente.";
  }

  function eje(svg, axis, transform) {
    svg.append("g").attr("transform", transform).call(axis)
      .call((s) => s.selectAll("text").attr("class", "t3")).call((s) => s.selectAll("line,path").attr("stroke", "var(--borde)"));
  }
  function rotulo(svg, x, y, texto, anchor, rot) {
    svg.append("text").attr("x", x).attr("y", y).attr("text-anchor", anchor).attr("class", "t3").style("font-size", "11px")
      .attr("transform", rot ? `rotate(${rot},${x},${y})` : null).text(texto);
  }
  function tipTrial(t) {
    return `<b>Trial ${t.n + 1}</b>${t.generacion != null ? ` · generación ${t.generacion}` : ""}<br>${textoParams(t.params)}` +
      `<br>RMSE ${App.fmt(t.rmse, 2)} · R² ${App.fmt(t.r2, 3)} · ${App.fmt(t.fit_s, 2)} s/fold` + (t.repetido ? "<br><i>Repetido: se reutiliza el resultado</i>" : "");
  }

  /* ---------- qué hizo el algoritmo en el trial elegido ---------- */
  function detalle(d, tr) {
    const c = dom.detalle;
    c.innerHTML = "";
    const n = d.trials.length, previo = Opt.t > 0 ? d.trials[Opt.t - 1].mejor_rmse : null;
    const mejora = previo == null || tr.rmse < previo - 1e-9;
    c.append(el("h3", {}, `Trial ${Opt.t + 1}`));
    c.append(el("div", { class: "chips", style: "margin-bottom:6px" },
      Object.entries(tr.params).map(([k, x]) => el("span", { class: "chip" }, k + " = ", el("b", {}, fmtValor(x))))));
    c.append(el("p", { class: "cifras-trial" },
      el("span", {}, "RMSE CV ", el("b", {}, App.fmt(tr.rmse, 2))), el("span", {}, "R² ", el("b", {}, App.fmt(tr.r2, 3))),
      el("span", {}, "Entrenamiento ", el("b", {}, App.fmt(tr.fit_s, 2) + " s/fold"))));
    if (tr.repetido) c.append(el("p", { class: "aviso-trial" }, "Esta combinación ya se había evaluado: se reutiliza su resultado sin volver a entrenar."));
    else if (d.sampler.id !== "NSGA-II") c.append(el("p", { class: "sutil" }, mejora
      ? (Opt.t === 0 ? "Primer trial: es el mejor por ahora." : `Nuevo mejor RMSE (antes ${App.fmt(previo, 2)}).`)
      : `No mejora el mejor RMSE hasta ahora (${App.fmt(previo, 2)}, trial ${tr.mejor_n + 1}).`));

    if (d.sampler.id === "Grid") {
      c.append(el("p", {}, `Es la combinación ${Opt.t + 1} de ${d.combinaciones.length} que evalúa, siguiendo el orden barajado ` +
        `(en el espacio de abajo aparece con borde naranjo). ${n - Opt.t - 1 > 0 ? `Quedan ${n - Opt.t - 1} por evaluar.` : "Con este trial se completa la grilla."}`));
    } else if (d.sampler.id === "TPE") {
      detalleTPE(c, d, tr);
    } else {
      detalleNSGA(c, d, tr);
    }
  }

  function detalleTPE(c, d, tr) {
    if (!tr.tpe || tr.tpe.fase === "aleatoria") {
      c.append(el("p", {}, `Fase aleatoria: los primeros ${d.sampler.n_inicial} trials eligen cada valor al azar para ` +
        "tener con qué separar buenos y malos."));
      return;
    }
    const tp = tr.tpe;
    c.append(el("p", {}, `Con los ${Opt.t} trials anteriores, el ${tp.n_buenos === 1 ? "mejor" : `${tp.n_buenos} mejores`} ` +
      `(trial ${tp.buenos.map((x) => x + 1).join(", ")}) forman el grupo bueno y el resto, el malo. ` +
      "Para cada hiperparámetro compara l(x), frecuencia entre los buenos, con g(x), entre los malos, y prefiere el valor con mayor l(x)/g(x)."));
    for (const [k, filas] of Object.entries(tp.dist)) {
      const caja = el("div", { class: "lg-param" }, el("div", { class: "lg-tit" }, k));
      for (const f of filas) {
        caja.append(el("div", { class: "lg-fila" + (f.elegido ? " elegido" : "") },
          el("span", { class: "lg-v" }, fmtValor(f.valor) + (f.elegido ? " ◀" : "")),
          el("span", { class: "lg-barras" },
            el("span", { class: "lg-b l", style: `width:${f.l * 100}%`, title: `l(x) = ${App.fmt(f.l, 2)}` }),
            el("span", { class: "lg-b g", style: `width:${f.g * 100}%`, title: `g(x) = ${App.fmt(f.g, 2)}` })),
          el("span", { class: "lg-r" }, f.razon == null ? "–" : "×" + App.fmt(f.razon, 2))));
      }
      c.append(caja);
    }
    c.append(el("p", { class: "nota-metodo" },
      el("span", { class: "lg-ley l" }), " l(x) buenos  ", el("span", { class: "lg-ley g" }), " g(x) malos  · ◀ valor que tomó el trial. " +
      "Estimación aproximada del Parzen categórico de Optuna (cada valor observado + un prior uniforme); " +
      "TPE además muestrea 24 candidatos de l(x), así que no siempre elige el valor de mayor razón."));
  }

  function detalleNSGA(c, d, tr) {
    const P = d.sampler.n_inicial, g = tr.generacion;
    if (g === 0) {
      c.append(el("p", {}, `Generación 0 (población de ${P}): este individuo se genera al azar.`));
    } else {
      const ant = d.trials.filter((t) => t.generacion === g - 1);
      c.append(el("p", {}, `Generación ${g}: hijo de padres elegidos entre la generación ${g - 1}, que se ordenó en frentes no dominados ` +
        "(RMSE y tiempo). Los padres se eligen por torneo, se cruzan heredando cada hiperparámetro de uno u otro y a veces se mutan."));
      const tab = el("div", { class: "tabla-mini cinco" });
      tab.append(el("div", { class: "cab" }, el("span", {}, `Generación ${g - 1}`), el("span", {}, "frente"), el("span", {}, "RMSE"), el("span", {}, "s/fold")));
      for (const p of ant.slice().sort((a, b) => a.frente_gen - b.frente_gen || a.rmse - b.rmse)) {
        tab.append(el("div", { style: p.frente_gen === 1 ? "font-weight:600" : "" }, el("span", { title: textoParams(p.params) }, `#${p.n + 1} · ${textoParams(p.params)}`),
          el("span", {}, p.frente_gen), el("span", {}, App.fmt(p.rmse, 2)), el("span", {}, App.fmt(p.fit_s, 2))));
      }
      c.append(tab);
    }
    const enPareto = tr.pareto_hasta.includes(tr.n);
    c.append(el("p", { class: "sutil", style: "margin-top:6px" }, enPareto
      ? "Con lo evaluado hasta ahora, este trial está en el frente de Pareto."
      : "Este trial queda dominado: hay otro con menor RMSE y menor tiempo a la vez."));
    c.append(el("p", { class: "sutil" }, `Frente de Pareto hasta aquí: trials ${tr.pareto_hasta.map((x) => x + 1).join(", ")}. ` +
      "Al final, para el modelo se toma el punto del frente con menor RMSE."));
  }

  /* ---------- espacio de búsqueda: cada combinación posible ---------- */
  function espacio(d) {
    const c = dom.espacio;
    c.innerHTML = "";
    const claves = Object.keys(d.espacio);
    const evaluado = new Map();
    d.trials.slice(0, Opt.t + 1).forEach((t) => { if (t.combo != null && !evaluado.has(t.combo)) evaluado.set(t.combo, t); });
    const actual = d.trials[Opt.t].combo;
    const mejor = d.trials[Opt.t].mejor_n;
    const mejorCombo = d.trials.find((t) => t.n === mejor)?.combo;
    d.combinaciones.forEach((cb, i) => {
      const t = evaluado.get(i);
      const ref = cb._rmse_grilla;
      const caja = el("div", {
        class: "combo" + (t ? " visto" : "") + (i === actual ? " actual" : ""),
        style: t ? `background:${Opt.color(t.rmse)};color:${Opt.color(t.rmse) && d3.lab(Opt.color(t.rmse)).l < 55 ? "#fff" : "#1f1d1a"}` : "",
        title: claves.map((k) => `${k} = ${fmtValor(cb[k])}`).join("\n") +
          (t ? `\nRMSE ${App.fmt(t.rmse, 2)} (trial ${t.n + 1})` : "\nNo evaluada todavía") +
          (ref != null && d.sampler.id !== "Grid" ? `\nEn la grilla completa: ${App.fmt(ref, 2)}` : ""),
      },
      el("div", { class: "combo-params" }, claves.map((k) => el("div", {}, el("span", {}, k), " ", el("b", {}, fmtValor(cb[k]))))),
      el("div", { class: "combo-rmse" }, t ? `${i === mejorCombo ? "★ " : ""}${App.fmt(t.rmse, 2)}`
        : ref != null && d.sampler.id !== "Grid" ? el("span", { class: "ref" }, `grilla ${App.fmt(ref, 2)}`) : "—"));
      c.append(caja);
    });
    dom.notaEspacio.textContent = d.sampler.id === "Grid"
      ? "Color = RMSE CV (azul = menor error, rojo = mayor). Se van coloreando en el orden en que la grilla las evalúa. ★ = mejor hasta ahora."
      : `Coloreadas: combinaciones que ${d.sampler.id} evaluó hasta este trial (azul = menor RMSE). En gris, el RMSE que obtuvo la grilla ` +
        "completa en las que no visitó, como referencia de lo que dejó sin explorar. ★ = mejor hasta ahora.";
  }

  function tabla(d) {
    const c = dom.tabla;
    c.innerHTML = "";
    const claves = Object.keys(d.espacio);
    const extra = d.sampler.id === "TPE" ? "fase" : d.sampler.id === "NSGA-II" ? "gen." : null;
    const cols = `40px ${extra ? "56px " : ""}repeat(${claves.length}, minmax(0, 1fr)) 70px 60px 70px`;
    const fila = (cls, celdas) => el("div", { class: cls, style: `grid-template-columns:${cols}` }, celdas);
    c.append(fila("cab", [el("span", {}, "#"), extra ? el("span", {}, extra) : null, ...claves.map((k) => el("span", { title: k }, k)),
      el("span", {}, "RMSE"), el("span", {}, "R²"), el("span", {}, "s/fold")]));
    d.trials.slice(0, Opt.t + 1).forEach((t, i) => {
      const f = fila((i === Opt.t ? "actual " : "") + (t.n === d.trials[Opt.t].mejor_n ? "mejor" : ""), [
        el("span", {}, t.n + 1),
        extra ? el("span", {}, d.sampler.id === "TPE" ? (t.tpe && t.tpe.fase === "tpe" ? "TPE" : "azar") : t.generacion) : null,
        ...claves.map((k) => el("span", {}, fmtValor(t.params[k]))),
        el("span", {}, App.fmt(t.rmse, 2) + (t.repetido ? " ↺" : "")), el("span", {}, App.fmt(t.r2, 3)), el("span", {}, App.fmt(t.fit_s, 2))]);
      f.addEventListener("click", () => { parar(); irA(i); });
      c.append(f);
    });
    c.append(el("p", { class: "nota-metodo" }, "↺ = combinación repetida (se reutiliza el resultado). En negrita, el mejor hasta el trial elegido. Clic en una fila para ir a ese trial."));
  }
})();
