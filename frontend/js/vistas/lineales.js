/* Vistas de modelos lineales (Lineal, Lasso, SGD, LinearSVR), GLM (Poisson, Gamma) y de kernel (SVR RBF, Nystroem). */
(function () {
  "use strict";
  const el = (...a) => App.el(...a);

  const TEXTOS = {
    linear: "Regresión lineal por mínimos cuadrados ordinarios: la predicción es una suma de coeficiente × variable, sin penalización.",
    lasso: "Regresión lineal con penalización L1: además de ajustar, empuja a cero los coeficientes poco útiles, así que elige variables.",
    sgd: "Regresión lineal ajustada con descenso de gradiente estocástico (con el objetivo estandarizado).",
    linear_svr: "SVM lineal para regresión: busca una recta que deje los errores dentro de un margen ε y penaliza lo que queda fuera.",
    poisson: "Modelo lineal generalizado con distribución de Poisson y enlace logarítmico: el modelo es lineal en log(puntaje).",
    gamma: "Modelo lineal generalizado con distribución Gamma y enlace logarítmico: el modelo es lineal en log(puntaje).",
  };

  /* ====================== Lineales y GLM ====================== */
  /* Vista principal: la función del modelo. Todo modelo lineal o GLM predice con una función de una sola
   * cantidad, la combinación lineal η = b + Σ βᵢ·xᵢ: ŷ = η·σ + μ (lineales, recta) o ŷ = exp(η) (Poisson y
   * Gamma, curva exponencial). Se dibuja esa función, los estudiantes de test (η, puntaje real) y la instancia
   * como un punto sobre la curva. Al lado, un corte 1D: la predicción al variar una sola variable. */
  const VAR_CORTE = "PTJE_NEM";

  function vistaLineal() {
    let est, formula, grafico, notaGrafico, corte, selCorte, notaCorte, aportes, ultima, varCorte = VAR_CORTE, pedidoCorte = 0;
    return {
      montar(cont, e) {
        est = e;
        const s = e.estructura;
        const log = s.enlace === "log";
        // por defecto se varía la variable más importante del modelo
        const imp = (s.importancia || []).find((f) => App.esquema.variables.some((v) => v.id === f.var));
        if (imp && varCorte === VAR_CORTE) varCorte = imp.var;
        const svr = s.curva && s.curva.epsilon_puntos != null;
        cont.append(App.cabecera(e, e.nombre, (TEXTOS[e.id] || "") + " " + (log
          ? "La predicción es exp(η), donde η es una suma de coeficiente × variable: abajo, la curva exponencial que forma esa función y el estudiante como un punto sobre ella."
          : "La predicción es una función lineal de η, la suma de coeficiente × variable: abajo, la recta que forma esa función y el estudiante como un punto sobre ella."),
          [["Enlace", log ? "log" : "identidad"], ["Coef. en cero", s.n_nulos]].concat(svr ? [["Tubo ε", `±${App.fmt(s.curva.epsilon_puntos, 1)} pts`]] : [])));
        formula = el("section", { class: "tarjeta" });
        cont.append(formula);
        const rej = el("div", { class: "rejilla-2b" });
        const izq = el("section", { class: "tarjeta" }, el("div", { class: "fila-titulo" },
          el("h2", {}, log ? "La curva del modelo" : svr ? "La recta del modelo y su margen" : "La recta del modelo"),
          el("span", { class: "sutil" }, "Puntos grises: estudiantes de test · naranjo: este estudiante")));
        grafico = el("div", { class: "lienzo", style: "height:360px;border:none" });
        notaGrafico = el("p", { class: "nota-metodo" });
        izq.append(grafico, notaGrafico);
        selCorte = el("select", { "aria-label": "Variable que se hace variar" });
        for (const v of App.esquema.variables) selCorte.append(el("option", { value: v.id }, v.nombre));
        selCorte.value = varCorte;
        selCorte.addEventListener("change", () => { varCorte = selCorte.value; pedirCorte(); });
        const der = el("section", { class: "tarjeta" }, el("div", { class: "fila-titulo" },
          el("h2", {}, "Variando una sola variable"), el("div", { class: "herramientas" }, selCorte)));
        corte = el("div", { class: "lienzo", style: "height:360px;border:none" });
        notaCorte = el("p", { class: "nota-metodo" });
        der.append(corte, notaCorte);
        rej.append(izq, der);
        cont.append(rej);
        aportes = el("div");
        cont.append(aportes);
        cont.append(coeficientes(s, log));
      },
      actualizar(resp) {
        const t = resp.traza, log = t.enlace === "log", s = est.estructura;
        ultima = t;
        formula.innerHTML = "";
        formula.append(el("div", { class: "fila-titulo" }, el("h2", {}, "Cómo se calcula")));
        formula.append(el("p", { class: "mono", style: "margin:2px 0" }, log
          ? `η = b + Σ βᵢ·xᵢ = ${App.fmt(t.eta, 4)}   →   ŷ = exp(η) = ${App.fmt(t.prediccion, 1)} pts`
          : s.y_escala !== 1
            ? `η = b + Σ βᵢ·xᵢ = ${App.fmt(t.eta, 4)}   →   ŷ = η · σ_y + μ_y = ${App.fmt(t.eta, 3)} · ${App.fmt(s.y_escala, 1)} + ${App.fmt(s.y_media, 1)} = ${App.fmt(t.prediccion, 1)} pts`
            : `ŷ = η = b + Σ βᵢ·xᵢ = ${App.fmt(t.prediccion, 1)} pts`));
        formula.append(el("p", { class: "sutil", style: "margin:4px 0 0" },
          "Las xᵢ son las 81 columnas ya preprocesadas (estandarizadas, one-hot y target encoding). " +
          (log ? "Como ŷ = exp(η), sumar a en η multiplica la predicción por eᵃ: por eso la función es una curva." :
            "Como ŷ depende de η de forma lineal, la función es una recta.")));
        dibujarFuncion(s, t);
        pedirCorte();
        aportes.innerHTML = "";
        const vars = t.variables.filter((f) => Math.abs(f.puntos) > 0.05);
        aportes.append(App.panelAportes ? App.panelAportes("Qué mueve a este estudiante sobre la curva",
          `Cuánto suma o resta cada variable (en puntos) respecto del estudiante promedio (${App.fmt(t.base, 1)} pts)` +
          (log ? "; con enlace log cada aporte es multiplicativo." : "."),
          vars.map((f) => ({ ...f, aporte: f.puntos })), 12) : el("div"));
      },
    };

    function dibujarFuncion(s, t) {
      const c = s.curva, log = s.enlace === "log";
      grafico.innerHTML = "";
      if (!c) return;
      const g = (eta) => (log ? Math.exp(eta) : eta * c.y_escala + c.y_media);
      const ancho = Math.max(grafico.clientWidth, 420), alto = 360, m = { l: 50, r: 16, t: 14, b: 40 };
      const svg = d3.select(grafico).append("svg").attr("viewBox", `0 0 ${ancho} ${alto}`);
      const etas = c.eta.concat([t.eta]);
      const [e0, e1] = d3.extent(etas), pad = (e1 - e0) * 0.06;
      const x = d3.scaleLinear().domain([e0 - pad, e1 + pad]).range([m.l, ancho - m.r]);
      const ys = c.y.filter((v) => v != null).concat([g(e0 - pad), g(e1 + pad), t.prediccion]);
      const y = d3.scaleLinear().domain([Math.max(50, d3.min(ys) - 20), Math.min(1100, d3.max(ys) + 20)]).nice().range([alto - m.b, m.t]);
      eje(svg, d3.axisBottom(x).ticks(6).tickFormat((v) => App.fmt(v, log ? 2 : 1)), `translate(0,${alto - m.b})`);
      eje(svg, d3.axisLeft(y).ticks(6).tickFormat((v) => App.fmt(v)), `translate(${m.l},0)`);
      rotulo(svg, (m.l + ancho - m.r) / 2, alto - 6, "η = b + Σ βᵢ·xᵢ  (combinación lineal de las columnas)", "middle");
      rotulo(svg, 13, (m.t + alto - m.b) / 2, "puntaje M1", "middle", -90);
      const malla = d3.range(0, 121).map((k) => x.domain()[0] + (k / 120) * (x.domain()[1] - x.domain()[0]));
      const clip = (v) => Math.max(y.domain()[0], Math.min(y.domain()[1], v));
      if (c.epsilon_puntos != null) {
        const eps = c.epsilon_puntos;
        svg.append("path").datum(malla).attr("fill", "var(--acento-suave)").attr("opacity", 0.7)
          .attr("d", d3.area().x((v) => x(v)).y0((v) => y(clip(g(v) - eps))).y1((v) => y(clip(g(v) + eps))));
      }
      svg.append("g").selectAll("circle").data(c.eta.map((v, i) => [v, c.y[i]]).filter((d) => d[1] != null)).join("circle")
        .attr("cx", (d) => x(d[0])).attr("cy", (d) => y(clip(d[1]))).attr("r", 2.4)
        .attr("fill", "var(--texto-3)").attr("opacity", 0.35);
      svg.append("path").datum(malla).attr("fill", "none").attr("stroke", "var(--pos)").attr("stroke-width", 2.5)
        .attr("d", d3.line().x((v) => x(v)).y((v) => y(clip(g(v)))));
      const real = App.estado.inst._y;
      const px = x(t.eta), py = y(clip(t.prediccion));
      if (real != null) {
        svg.append("line").attr("x1", px).attr("x2", px).attr("y1", py).attr("y2", y(clip(real)))
          .attr("stroke", "var(--acento)").attr("stroke-dasharray", "3 3");
        svg.append("circle").attr("cx", px).attr("cy", y(clip(real))).attr("r", 5).attr("fill", "var(--panel)")
          .attr("stroke", "var(--acento)").attr("stroke-width", 2);
        svg.append("text").attr("x", px + 8).attr("y", y(clip(real)) + 4).attr("class", "t2").style("font-size", "11px")
          .text(`real ${App.fmt(real)}`);
      }
      svg.append("circle").attr("cx", px).attr("cy", py).attr("r", 7).attr("fill", "var(--acento)")
        .attr("stroke", "var(--panel)").attr("stroke-width", 2);
      svg.append("text").attr("x", px - 10).attr("y", py - 10).attr("text-anchor", "end").style("font-size", "12px")
        .style("font-weight", 700).attr("fill", "var(--acento)").text(`ŷ = ${App.fmt(t.prediccion, 1)}`);
      notaGrafico.textContent = (c.epsilon_puntos != null
        ? `LinearSVR también es lineal: en las 81 columnas es un hiperplano, pero proyectado sobre su dirección de coeficientes se ve como esta recta. ` +
          `La banda es el tubo ε (±${App.fmt(c.epsilon_puntos, 1)} pts): los errores dentro de él no se penalizan; los estudiantes fuera del tubo son los que definen la recta (vectores de soporte). `
        : log ? "La curva se dobla porque ŷ = exp(η): el mismo aumento de η sube más puntos cuando la predicción ya es alta. "
          : "") +
        "Cada punto gris es un estudiante de test ubicado en su η y su puntaje real: la distancia vertical a la función es el error del modelo." +
        (real == null ? " Con datos personalizados no hay puntaje real de referencia." : "");
    }

    async function pedirCorte() {
      const yo = ++pedidoCorte;
      const valores = {};
      for (const v of App.esquema.variables) valores[v.id] = App.estado.inst[v.id];
      try {
        const r = await App.pedir("/corte", { estimador: est.id, valores, variable: varCorte });
        if (yo === pedidoCorte) dibujarCorte(r);
      } catch (e) { corte.innerHTML = ""; notaCorte.textContent = "No se pudo calcular el corte: " + e.message; }
    }

    function dibujarCorte(r) {
      corte.innerHTML = "";
      const ancho = Math.max(corte.clientWidth, 380), alto = 360;
      if (r.tipo === "num") {
        const m = { l: 50, r: 16, t: 14, b: 40 };
        const svg = d3.select(corte).append("svg").attr("viewBox", `0 0 ${ancho} ${alto}`);
        const pts = r.x.map((v, i) => [v, r.y[i]]).sort((a, b) => a[0] - b[0]);
        const x = d3.scaleLinear().domain(d3.extent(r.x)).range([m.l, ancho - m.r]);
        const y = d3.scaleLinear().domain(d3.extent(r.y.concat([r.prediccion]))).nice().range([alto - m.b, m.t]);
        eje(svg, d3.axisBottom(x).ticks(6).tickFormat((v) => App.fmt(v, Math.abs(x.domain()[1]) < 20 ? 1 : 0)), `translate(0,${alto - m.b})`);
        eje(svg, d3.axisLeft(y).ticks(6).tickFormat((v) => App.fmt(v)), `translate(${m.l},0)`);
        rotulo(svg, (m.l + ancho - m.r) / 2, alto - 6, r.nombre, "middle");
        rotulo(svg, 13, (m.t + alto - m.b) / 2, "predicción (pts)", "middle", -90);
        svg.append("path").datum(pts).attr("fill", "none").attr("stroke", "var(--pos)").attr("stroke-width", 2.5)
          .attr("d", d3.line().x((d) => x(d[0])).y((d) => y(d[1])));
        svg.append("circle").attr("cx", x(Number(r.actual))).attr("cy", y(r.prediccion)).attr("r", 7)
          .attr("fill", "var(--acento)").attr("stroke", "var(--panel)").attr("stroke-width", 2);
        svg.append("text").attr("x", x(Number(r.actual)) + 10).attr("y", y(r.prediccion) - 8).style("font-size", "12px")
          .style("font-weight", 700).attr("fill", "var(--acento)").text(`${App.fmt(Number(r.actual), 2)} → ${App.fmt(r.prediccion, 1)}`);
      } else {
        const items = r.x.map((v, i) => ({ etq: r.etiquetas[i] === String(v) ? String(v) : `${r.etiquetas[i]}`, v: r.y[i] - r.prediccion,
          actual: String(v) === String(r.actual), pred: r.y[i] })).sort((a, b) => b.pred - a.pred);
        const lista = App.barras(items.map((it) => ({ ...it, etq: (it.actual ? "● " : "") + it.etq,
          tip: `<b>${it.etq}</b><br>Predicción ${App.fmt(it.pred, 1)} pts (${App.fmtSigno(it.v, 1)})` })), (v) => App.fmtSigno(v, 1));
        corte.append(el("div", { style: "max-height:360px;overflow-y:auto;padding:4px 2px" }, lista));
      }
      notaCorte.textContent = r.tipo === "num"
        ? `Predicción del modelo si solo cambiara ${r.nombre}, con todo lo demás fijo en los datos de este estudiante. ` +
          (est.estructura.enlace === "log" ? "En Poisson y Gamma el corte también es una curva exponencial." : "En un modelo lineal el corte es una recta.") +
          " Ojo: NEM, ranking y promedio de notas están muy correlacionados y el modelo reparte el efecto entre ellos, así que mover solo uno " +
          "lleva a combinaciones que no ocurren en la realidad y el efecto se ve exagerado (o incluso con el signo contrario)."
        : `Diferencia de la predicción si ${r.nombre} tomara cada valor (● = valor actual), con todo lo demás fijo.` +
          (r.x.length >= 25 ? " Se muestran las categorías más frecuentes." : "");
    }
  }

  function eje(svg, axis, transform) {
    svg.append("g").attr("transform", transform).call(axis)
      .call((s) => s.selectAll("text").attr("class", "t3")).call((s) => s.selectAll("line,path").attr("stroke", "var(--borde)"));
  }
  function rotulo(svg, x, y, texto, anchor, rot) {
    svg.append("text").attr("x", x).attr("y", y).attr("text-anchor", anchor).attr("class", "t3").style("font-size", "11px")
      .attr("transform", rot ? `rotate(${rot},${x},${y})` : null).text(texto);
  }

  function coeficientes(s, log) {
    const sec = el("section", { class: "tarjeta" }, el("div", { class: "fila-titulo" }, el("h2", {}, "Arquitectura: los coeficientes"),
      el("span", { class: "sutil" }, log ? "β en log-puntos por unidad de x" : "β en puntos por unidad de x (x estandarizada)")));
    const orden = [...s.coeficientes].sort((a, b) => Math.abs(b.coef) - Math.abs(a.coef));
    const top = orden.slice(0, 24);
    sec.append(App.barras(top.map((c) => ({ etq: c.etq, v: c.coef })), (v) => App.fmt(v, log ? 4 : 1)));
    sec.append(el("p", { class: "nota-metodo" }, `Se muestran los ${top.length} coeficientes de mayor magnitud de ${s.coeficientes.length}` +
      (s.n_nulos ? `; ${s.n_nulos} quedaron exactamente en cero.` : ".")));
    return sec;
  }

  App.vista("lineal", vistaLineal());
  App.vista("glm", vistaLineal());

  /* ====================== Kernel: SVR RBF y Nystroem ====================== */
  App.vista("kernel", (() => {
    let est, mapa, cascada, lista, nota;
    return {
      montar(cont, e) {
        est = e;
        const s = e.estructura;
        const svr = s.tipo === "svr";
        cont.append(App.cabecera(e, e.nombre, svr
          ? `SVR con kernel RBF. La predicción es una suma ponderada de similitudes con ${App.fmt(s.n_puntos)} vectores de soporte ` +
            "(estudiantes de entrenamiento que quedaron en el borde o fuera del margen): ŷ = b + Σ αᵢ·k(x, zᵢ), con k = exp(−γ‖x − zᵢ‖²). " +
            "Los vectores de soporte parecidos a la instancia (k cercano a 1) son los que deciden."
          : `Aproximación de Nystroem: se eligen ${s.n_puntos} estudiantes de referencia, se mide la similitud RBF con cada uno y ` +
            "un SVR lineal combina esas similitudes. Equivale a ŷ = b + Σ uᵢ·k(x, zᵢ), igual que un SVR con kernel pero con pocos puntos.",
          [["Puntos", App.fmt(s.n_puntos)]]));
        const rej = el("div", { class: "rejilla-2" });
        const izq = el("section", { class: "tarjeta" }, el("div", { class: "fila-titulo" },
          el("h2", {}, svr ? "Vectores de soporte (proyección PCA)" : "Puntos de referencia (proyección PCA)"),
          el("span", { class: "sutil" }, "Color = aporte a esta predicción · tamaño = |aporte| · ★ = instancia")));
        mapa = el("div", { class: "lienzo", style: "height:420px;border:none" });
        nota = el("p", { class: "nota-metodo" });
        izq.append(mapa, nota);
        const der = el("section", { class: "tarjeta" }, el("div", { class: "fila-titulo" }, el("h2", {}, "Suma de aportes")));
        cascada = el("div", { class: "lienzo", style: "border:none" });
        der.append(cascada);
        rej.append(izq, der);
        cont.append(rej);
        lista = el("section", { class: "tarjeta" });
        cont.append(lista);
      },
      actualizar(resp) {
        const t = resp.traza, s = est.estructura;
        dibujarMapa(s, t);
        cascada.innerHTML = "";
        App.cascada(cascada, t.b, [
          { etq: "Puntos que suben", v: t.suma_pos }, { etq: "Puntos que bajan", v: t.suma_neg },
        ], t.prediccion, { etqBase: "Sesgo b" });
        cascada.append(el("p", { class: "nota-metodo" }, `${App.fmt(t.n_relevantes)} de ${App.fmt(s.n_puntos)} puntos tienen similitud > 0,01 con la instancia; ` +
          "el resto casi no aporta."));
        lista.innerHTML = "";
        lista.append(el("div", { class: "fila-titulo" }, el("h2", {}, "Los puntos que más pesan en esta predicción"),
          el("span", { class: "sutil" }, `Instancia: ${t.perfil_instancia}`)));
        const tab = el("div", { class: "tabla-mini cinco" });
        tab.append(el("div", { class: "cab" }, el("span", {}, "Perfil del punto"), el("span", {}, "similitud k"), el("span", {}, "α"), el("span", {}, "aporte α·k")));
        for (const p of t.top) {
          tab.append(el("div", {}, el("span", {}, `#${p.idx} · ${p.perfil}`), el("span", {}, App.fmt(p.k, 3)), el("span", {}, App.fmt(p.alfa, 1)),
            el("span", { style: `color:${p.aporte >= 0 ? "var(--pos)" : "var(--neg)"}` }, App.fmtSigno(p.aporte, 1))));
        }
        lista.append(tab);
      },
    };
    function dibujarMapa(s, t) {
      mapa.innerHTML = "";
      const ancho = Math.max(mapa.clientWidth, 420), alto = 420, m = 18;
      const svg = d3.select(mapa).append("svg").attr("viewBox", `0 0 ${ancho} ${alto}`);
      const pts = s.puntos.map((p, k) => ({ x: p[0], y: p[1], a: t.aportes_muestra[k] }));
      const xs = pts.map((p) => p.x).concat([t.instancia_xy[0]]), ys = pts.map((p) => p.y).concat([t.instancia_xy[1]]);
      const x = d3.scaleLinear().domain(d3.extent(xs)).nice().range([m, ancho - m]);
      const y = d3.scaleLinear().domain(d3.extent(ys)).nice().range([alto - m, m]);
      const amax = d3.max(pts, (p) => Math.abs(p.a)) || 1;
      const col = d3.scaleDiverging(d3.interpolateRgbBasis(["#c4453c", "#e8e4dc", "#2f6fb3"])).domain([-amax, 0, amax]);
      const r = d3.scaleSqrt().domain([0, amax]).range([1.6, 7]);
      const orden = [...pts].sort((a, b) => Math.abs(a.a) - Math.abs(b.a));
      svg.append("g").selectAll("circle").data(orden).join("circle")
        .attr("cx", (p) => x(p.x)).attr("cy", (p) => y(p.y)).attr("r", (p) => r(Math.abs(p.a)))
        .attr("fill", (p) => col(p.a)).attr("opacity", (p) => 0.35 + 0.65 * Math.min(1, Math.abs(p.a) / amax * 3));
      const [ix, iy] = t.instancia_xy;
      svg.append("path").attr("d", d3.symbol(d3.symbolStar, 260)()).attr("transform", `translate(${x(ix)},${y(iy)})`)
        .attr("fill", "var(--acento)").attr("stroke", "var(--panel)").attr("stroke-width", 1.5);
      nota.textContent = `Muestra de ${pts.length} puntos. Los dos ejes principales explican ${App.fmt((s.pca_varianza[0] + s.pca_varianza[1]) * 100)}% ` +
        "de la varianza, así que la cercanía en el plano es solo aproximada: la similitud real se mide en las 81 dimensiones.";
    }
  })());
})();
