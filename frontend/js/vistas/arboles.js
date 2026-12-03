/* Vistas de modelos basados en árboles: árbol de decisión, Random Forest, AdaBoost y gradient boosting. */
(function () {
  "use strict";
  const el = (...a) => App.el(...a);

  /* Panel de aportes por variable (Saabas en árboles, SHAP en boosting) */
  function panelAportes(titulo, nota, variables, top = 14) {
    const sec = el("section", { class: "tarjeta" }, el("div", { class: "fila-titulo" }, el("h2", {}, titulo)));
    if (nota) sec.append(el("p", { class: "sutil", style: "margin:0 0 8px" }, nota));
    sec.append(App.barras(variables.slice(0, top).map((f) => ({
      etq: f.etq, v: f.aporte, tip: `<b>${f.etq}</b><br>Valor: ${f.valor}<br>${App.fmtSigno(f.aporte, 1)} pts`,
    })), (v) => App.fmtSigno(v, 1)));
    return sec;
  }
  App.panelAportes = panelAportes;

  /* ====================== Árbol de decisión ====================== */
  App.vista("arbol", (() => {
    let visor, xai, est;
    return {
      montar(cont, e) {
        est = e;
        const a = e.estructura.arbol;
        cont.append(App.cabecera(e, "Árbol de decisión",
          "Cada nodo pregunta por una variable y envía a la instancia a la izquierda (sí) o a la derecha (no). " +
          "La predicción es el puntaje promedio de los estudiantes de entrenamiento que llegaron a la misma hoja. " +
          "El color del nodo es ese promedio y su tamaño, cuántos estudiantes pasan por él.",
          [["Profundidad", a.profundidad], ["Hojas", a.hojas], ["Nodos", a.n_nodos]]));
        visor = VisorArbol.crear(cont, { unidades: "puntaje", alto: 620 });
        xai = App.xai.crear(cont, { metodo: "Saabas (ruta del árbol)", importancia: e.estructura.importancia,
          descripcion: "Cada pregunta de la ruta cambia el promedio del nodo; ese cambio se atribuye a la variable preguntada.",
          notaImportancia: "Importancia por reducción de impureza en el entrenamiento: no depende del estudiante elegido." });
        visor.cargado = false;
      },
      actualizar(resp) {
        const t = resp.traza;
        if (!visor.cargado) { visor.cargar({ ...est.estructura.arbol, ruta: t.ruta, pasos: t.pasos }); visor.cargado = true; }
        else visor.ruta(t.ruta, t.pasos);
        xai.actualizar({ base: t.base, prediccion: resp.prediccion ?? t.prediccion, variables: t.variables, etqBase: "Raíz del árbol, media del train" });
      },
    };
  })());

  /* Selector de árbol individual + visor (para ensambles) */
  function selectorArbol(cont, n, unidades, etiqueta) {
    const sec = el("section", { class: "tarjeta", style: "display:flex;flex-direction:column;gap:8px" });
    const titulo = el("h2", {}, "Árbol individual");
    const num = el("input", { type: "number", min: 1, max: n, value: 1, style: "width:70px" });
    sec.append(el("div", { class: "fila-titulo" }, titulo,
      el("div", { class: "herramientas" }, el("span", { class: "sutil" }, etiqueta),
        el("button", { onclick: () => elegir(Number(num.value) - 1 - 1) }, "‹"), num,
        el("button", { onclick: () => elegir(Number(num.value) - 1 + 1) }, "›"), el("span", { class: "sutil" }, `de ${n}`))));
    num.addEventListener("change", () => elegir(Number(num.value) - 1));
    cont.append(sec);
    const visor = VisorArbol.crear(sec, { unidades, general: false, alto: 520 });
    let k = 0, pedido = 0;
    async function elegir(nuevo) {
      k = Math.max(0, Math.min(n - 1, nuevo));
      num.value = k + 1;
      const yo = ++pedido;
      try {
        const a = await App.pedirArbol(k);
        if (yo === pedido) { visor.cargar(a); obj.alCambiar && obj.alCambiar(k); }
      } catch (e) { titulo.textContent = "Árbol individual (error: " + e.message + ")"; }
    }
    const obj = { elegir, actual: () => k, refrescar: () => elegir(k), elemento: sec };
    return obj;
  }

  /* ====================== Random Forest ====================== */
  /* Lista de árboles (cada ítem = predicción de ese árbol para la instancia); al hacer clic se muestra el árbol
   * con el recorrido de la instancia hasta su hoja. */
  App.vista("bosque", (() => {
    let est, lista, resumen, titulo, sub, visor, xai, ultima, orden = "numero", k = 0, pedido = 0;
    return {
      montar(cont, e) {
        est = e;
        const s = e.estructura;
        cont.append(App.cabecera(e, "Random Forest",
          `Promedio de ${s.n_arboles} árboles. Cada uno se entrenó con una muestra bootstrap y en cada corte solo ve ` +
          "una fracción de las variables, así que se equivocan de forma distinta y al promediarlos el error baja. " +
          "Abajo, lo que predice cada árbol para este estudiante: haz clic en uno para ver el árbol y su recorrido.",
          [["Árboles", s.n_arboles], ["Prof. media", s.profundidad_media], ["Hojas media", App.fmt(s.hojas_media)]]));
        const sec = el("section", { class: "tarjeta" });
        const selOrden = el("select", { "aria-label": "Ordenar árboles" },
          el("option", { value: "numero" }, "Ordenar por número"), el("option", { value: "pred" }, "Ordenar por predicción"));
        selOrden.addEventListener("change", () => { orden = selOrden.value; pintarLista(); });
        sec.append(el("div", { class: "fila-titulo" }, el("h2", {}, "Resultado de cada árbol"),
          el("div", { class: "herramientas" }, selOrden)));
        resumen = el("p", { class: "sutil", style: "margin:0 0 8px" });
        lista = el("div", { class: "lista-arboles", role: "listbox", "aria-label": "Árboles del bosque" });
        sec.append(resumen, lista);
        cont.append(sec);
        const secArbol = el("section", { class: "tarjeta", style: "display:flex;flex-direction:column;gap:8px" });
        titulo = el("h2", {}, "Árbol 1");
        sub = el("span", { class: "sutil" });
        secArbol.append(el("div", { class: "fila-titulo" }, titulo, sub));
        cont.append(secArbol);
        visor = VisorArbol.crear(secArbol, { unidades: "puntaje", general: false, alto: 520 });
        xai = App.xai.crear(cont, { metodo: "Saabas (promedio entre árboles)", importancia: e.estructura.importancia,
          descripcion: "En cada árbol se atribuye a cada variable lo que su pregunta cambia el promedio del nodo; se promedia entre los árboles.",
          notaImportancia: "Importancia por reducción de impureza, promediada entre los árboles: no depende del estudiante elegido." });
        k = 0;
      },
      actualizar(resp) {
        ultima = resp.traza;
        pintarLista();
        xai.actualizar({ base: ultima.base, prediccion: resp.prediccion ?? ultima.prediccion, variables: ultima.variables, etqBase: "Media del train" });
        elegir(k);
      },
    };
    function pintarLista() {
      if (!ultima) return;
      const t = ultima, real = App.estado.inst._y;
      const datos = t.preds.map((p, i) => ({ p, i }));
      if (orden === "pred") datos.sort((a, b) => b.p - a.p);
      const ext = d3.extent(t.preds.concat([t.prediccion]));
      const x = d3.scaleLinear().domain([ext[0] - 5, ext[1] + 5]).range([0, 100]);
      const sd = d3.deviation(t.preds) || 0;
      resumen.textContent = `Promedio de los ${t.preds.length} árboles = ${App.fmt(t.prediccion, 1)} pts (la predicción del bosque) · ` +
        `rango ${App.fmt(ext[0])}–${App.fmt(ext[1])} · desviación entre árboles ${App.fmt(sd, 1)} pts` +
        (real != null ? ` · puntaje real ${App.fmt(real)}` : "") + ". La barra ubica cada árbol en ese rango; la marca es el promedio.";
      lista.innerHTML = "";
      for (const d of datos) {
        const dif = d.p - t.prediccion;
        const item = el("button", { class: "item-arbol" + (d.i === k ? " actual" : ""), role: "option",
          "aria-selected": d.i === k ? "true" : "false", title: `Ver el árbol ${d.i + 1} y su recorrido`,
          onclick: () => elegir(d.i) },
          el("span", { class: "n" }, `Árbol ${d.i + 1}`),
          el("span", { class: "v" }, App.fmt(d.p, 1)),
          el("span", { class: "d", style: `color:${dif >= 0 ? "var(--pos)" : "var(--neg)"}` }, App.fmtSigno(dif, 1)),
          el("span", { class: "pista" },
            el("span", { class: "media", style: `left:${x(t.prediccion)}%` }),
            el("span", { class: "punto", style: `left:${x(d.p)}%;background:${App.colorPuntaje(d.p)}` })));
        lista.append(item);
      }
    }
    async function elegir(nuevo) {
      const n = est.estructura.n_arboles;
      k = Math.max(0, Math.min(n - 1, nuevo));
      lista.querySelectorAll(".item-arbol").forEach((b) => {
        const sel = b.querySelector(".n").textContent === `Árbol ${k + 1}`;
        b.classList.toggle("actual", sel);
        b.setAttribute("aria-selected", sel ? "true" : "false");
      });
      titulo.textContent = `Árbol ${k + 1}: recorrido del estudiante`;
      if (ultima) sub.textContent = `Este árbol predice ${App.fmt(ultima.preds[k], 1)} pts; el bosque, ${App.fmt(ultima.prediccion, 1)} pts`;
      const yo = ++pedido;
      try {
        const a = await App.pedirArbol(k);
        if (yo === pedido) visor.cargar(a);
      } catch (e) { sub.textContent = "No se pudo cargar el árbol: " + e.message; }
    }
  })());

  /* ====================== AdaBoost ====================== */
  App.vista("adaboost", (() => {
    let est, lienzo, resumen, selector, ultima, xai;
    return {
      montar(cont, e) {
        est = e;
        const s = e.estructura;
        cont.append(App.cabecera(e, "AdaBoost (R2)",
          `${s.n_arboles} árboles entrenados en secuencia: cada uno da más peso a los estudiantes que los anteriores predijeron peor, ` +
          "y recibe un voto según su error. La predicción no es un promedio: es la mediana ponderada de los árboles, " +
          "es decir, la predicción del árbol donde el peso acumulado (ordenando por predicción) cruza el 50 %.",
          [["Árboles", s.n_arboles], ["Prof. media", s.profundidad_media]]));
        const sec = el("section", { class: "tarjeta" }, el("div", { class: "fila-titulo" },
          el("h2", {}, "Mediana ponderada"), el("span", { class: "sutil" }, "Árboles ordenados por su predicción · ancho = peso del voto · clic para ver el árbol")));
        lienzo = el("div", { class: "lienzo", style: "height:260px;border:none" });
        resumen = el("p", { class: "nota-metodo" });
        sec.append(lienzo, resumen);
        cont.append(sec);
        selector = selectorArbol(cont, s.n_arboles, "puntaje", "Ver árbol");
        selector.alCambiar = () => ultima && dibujar(ultima);
        xai = App.xai.crear(cont, { metodo: "Saabas (árbol mediana)", importancia: e.estructura.importancia,
          descripcion: "Como la predicción es la del árbol mediana, los aportes son los de la ruta de ese árbol: suman exactamente la predicción.",
          notaImportancia: "Importancia por reducción de impureza, ponderada por el voto de cada árbol: no depende del estudiante elegido." });
      },
      actualizar(resp) {
        ultima = resp.traza;
        dibujar(ultima);
        xai.actualizar({ base: ultima.base, prediccion: resp.prediccion ?? ultima.prediccion, variables: ultima.variables,
          etqBase: `Raíz del árbol ${ultima.elegido + 1}` });
        if (resp.traza && selector.actual() === 0 && !selector.iniciado) { selector.iniciado = true; selector.elegir(ultima.elegido); }
        else selector.refrescar();
      },
    };
    function dibujar(t) {
      lienzo.innerHTML = "";
      const ancho = Math.max(lienzo.clientWidth, 500), alto = 260, m = { l: 46, r: 16, t: 14, b: 34 };
      const svg = d3.select(lienzo).append("svg").attr("viewBox", `0 0 ${ancho} ${alto}`);
      const total = d3.sum(t.pesos);
      let acc = 0;
      const barras = t.orden.map((k) => { const d = { k, p: t.preds[k], w: t.pesos[k], x0: acc }; acc += t.pesos[k]; d.x1 = acc; return d; });
      const x = d3.scaleLinear().domain([0, total]).range([m.l, ancho - m.r]);
      const y = d3.scaleLinear().domain(d3.extent(t.preds)).nice().range([alto - m.b, m.t]);
      svg.append("g").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5))
        .call((s) => s.selectAll("text").attr("class", "t3")).call((s) => s.selectAll("line,path").attr("stroke", "var(--borde)"));
      svg.append("g").attr("transform", `translate(0,${alto - m.b})`).call(d3.axisBottom(x).ticks(5).tickFormat((v) => `${Math.round((v / total) * 100)}%`))
        .call((s) => s.selectAll("text").attr("class", "t3")).call((s) => s.selectAll("line,path").attr("stroke", "var(--borde)"));
      svg.append("text").attr("x", ancho - m.r).attr("y", alto - 4).attr("text-anchor", "end").attr("class", "t3").style("font-size", "10.5px").text("peso acumulado");
      const sel = selector.actual();
      svg.append("g").selectAll("rect").data(barras).join("rect")
        .attr("x", (d) => x(d.x0)).attr("width", (d) => Math.max(0.8, x(d.x1) - x(d.x0) - 0.4))
        .attr("y", (d) => y(d.p) - 3).attr("height", 6)
        .attr("fill", (d) => (d.k === t.elegido ? "var(--acento)" : App.colorPuntaje(d.p)))
        .attr("stroke", (d) => (d.k === sel ? "var(--texto)" : "none")).style("cursor", "pointer")
        .on("click", (ev, d) => selector.elegir(d.k))
        .on("mousemove", (ev, d) => App.tooltip.mostrar(ev, `<b>Árbol ${d.k + 1}</b><br>Predice ${App.fmt(d.p, 1)} pts<br>Peso ${App.fmt(d.w, 3)}` +
          (d.k === t.elegido ? "<br><b>Es la mediana ponderada</b>" : "")))
        .on("mouseleave", () => App.tooltip.ocultar());
      svg.append("line").attr("x1", x(total / 2)).attr("x2", x(total / 2)).attr("y1", m.t).attr("y2", alto - m.b)
        .attr("stroke", "var(--texto-3)").attr("stroke-dasharray", "4 3");
      svg.append("text").attr("x", x(total / 2) + 4).attr("y", m.t + 10).attr("class", "t3").style("font-size", "10.5px").text("50 % del peso");
      svg.append("line").attr("x1", m.l).attr("x2", ancho - m.r).attr("y1", y(t.prediccion)).attr("y2", y(t.prediccion))
        .attr("stroke", "var(--acento)").attr("stroke-width", 1.2).attr("opacity", 0.7);
      resumen.textContent = `La mediana ponderada es el árbol ${t.elegido + 1}, que predice ${App.fmt(t.prediccion, 1)} pts. ` +
        `Como comparación, el promedio ponderado de todos los árboles sería ${App.fmt(t.media_ponderada, 1)} pts.`;
    }
  })());

  /* ====================== Gradient boosting (XGBoost, LightGBM, CatBoost) ====================== */
  App.vista("boosting", (() => {
    let est, lienzo, xai, selector, ultima;
    const nombres = { xgboost: "XGBoost", lightgbm: "LightGBM", catboost: "CatBoost" };
    return {
      montar(cont, e) {
        est = e;
        const s = e.estructura;
        const extra = s.motor === "catboost"
          ? " CatBoost usa árboles simétricos: todos los nodos de un mismo nivel hacen la misma pregunta."
          : s.motor === "lightgbm" ? " LightGBM hace crecer cada árbol hoja por hoja (no nivel por nivel), por eso sus árboles son asimétricos." : "";
        cont.append(App.cabecera(e, nombres[s.motor] || e.nombre,
          `Suma de ${s.n_arboles} árboles pequeños. Cada árbol se entrenó para corregir el error que dejaban los anteriores, ` +
          `así que su hoja no es un puntaje sino un ajuste de unos pocos puntos (ya multiplicado por el learning rate).${extra} ` +
          "Abajo se ve cómo la predicción se va construyendo árbol a árbol.",
          [["Árboles", s.n_arboles], ["Prof. máx.", s.profundidad_max], ["Hojas media", s.hojas_media], ["Valor inicial", App.fmt(s.base, 1)]]));
        const sec = el("section", { class: "tarjeta" }, el("div", { class: "fila-titulo" },
          el("h2", {}, "La predicción, árbol a árbol"), el("span", { class: "sutil" }, "Línea = valor acumulado · barras = lo que suma cada árbol · clic para ver el árbol")));
        lienzo = el("div", { class: "lienzo", style: "height:300px;border:none" });
        sec.append(lienzo);
        cont.append(sec);
        selector = selectorArbol(cont, s.n_arboles, "aporte", "Ver árbol");
        selector.alCambiar = () => ultima && dibujar(ultima);
        xai = App.xai.crear(cont, { metodo: "SHAP (TreeSHAP)", importancia: e.estructura.importancia,
          descripcion: "Valores SHAP exactos para árboles, calculados por la librería.",
          notaImportancia: "Importancia por ganancia en el entrenamiento: no depende del estudiante elegido." });
      },
      actualizar(resp) {
        ultima = resp.traza;
        dibujar(ultima);
        xai.actualizar({ base: ultima.shap_base, prediccion: resp.prediccion ?? ultima.prediccion, variables: ultima.variables, etqBase: "Predicción media del train" });
        selector.refrescar();
      },
    };
    function dibujar(t) {
      lienzo.innerHTML = "";
      const ancho = Math.max(lienzo.clientWidth, 500), alto = 300, m = { l: 46, r: 46, t: 14, b: 30 };
      const svg = d3.select(lienzo).append("svg").attr("viewBox", `0 0 ${ancho} ${alto}`);
      const n = t.hojas.length;
      const acum = [t.base];
      t.hojas.forEach((h) => acum.push(acum.at(-1) + h));
      const x = d3.scaleLinear().domain([0, n]).range([m.l, ancho - m.r]);
      const y = d3.scaleLinear().domain(d3.extent(acum.concat(App.estado.inst._y != null ? [App.estado.inst._y] : []))).nice().range([alto - m.b - 70, m.t]);
      const maxH = d3.max(t.hojas, Math.abs) || 1;
      const yb = d3.scaleLinear().domain([-maxH, maxH]).range([alto - m.b, alto - m.b - 60]);
      svg.append("g").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5))
        .call((s) => s.selectAll("text").attr("class", "t3")).call((s) => s.selectAll("line,path").attr("stroke", "var(--borde)"));
      svg.append("g").attr("transform", `translate(0,${alto - m.b})`).call(d3.axisBottom(x).ticks(8))
        .call((s) => s.selectAll("text").attr("class", "t3")).call((s) => s.selectAll("line,path").attr("stroke", "var(--borde)"));
      svg.append("g").attr("transform", `translate(${ancho - m.r},0)`).call(d3.axisRight(yb).ticks(3))
        .call((s) => s.selectAll("text").attr("class", "t3")).call((s) => s.selectAll("line,path").attr("stroke", "var(--borde)"));
      const bw = Math.max(0.6, (ancho - m.l - m.r) / n - 0.3);
      const sel = selector.actual();
      svg.append("g").selectAll("rect").data(t.hojas).join("rect")
        .attr("x", (h, k) => x(k)).attr("width", bw)
        .attr("y", (h) => Math.min(yb(h), yb(0))).attr("height", (h) => Math.abs(yb(h) - yb(0)))
        .attr("fill", (h, k) => (k === sel ? "var(--acento)" : h >= 0 ? "var(--pos)" : "var(--neg)")).attr("opacity", 0.85);
      svg.append("path").attr("d", d3.line().x((v, k) => x(k)).y((v) => y(v))(acum))
        .attr("fill", "none").attr("stroke", "var(--acento)").attr("stroke-width", 2);
      if (App.estado.inst._y != null) {
        svg.append("line").attr("x1", m.l).attr("x2", ancho - m.r).attr("y1", y(App.estado.inst._y)).attr("y2", y(App.estado.inst._y))
          .attr("stroke", "var(--texto-3)").attr("stroke-dasharray", "4 3");
        svg.append("text").attr("x", ancho - m.r - 4).attr("y", y(App.estado.inst._y) - 4).attr("text-anchor", "end")
          .attr("class", "t3").style("font-size", "10.5px").text(`real ${App.fmt(App.estado.inst._y)}`);
      }
      svg.append("circle").attr("cx", x(n)).attr("cy", y(acum.at(-1))).attr("r", 5).attr("fill", "var(--acento)");
      svg.append("text").attr("x", x(n) - 8).attr("y", y(acum.at(-1)) - 8).attr("text-anchor", "end").style("font-size", "11.5px")
        .style("font-weight", 600).attr("fill", "var(--acento)").text(`${App.fmt(t.prediccion, 1)} pts`);
      svg.append("text").attr("x", x(0) + 6).attr("y", y(t.base) + 14).attr("class", "t3").style("font-size", "10.5px")
        .text(`inicio ${App.fmt(t.base, 1)}`);
      svg.append("line").attr("x1", x(sel) + bw / 2).attr("x2", x(sel) + bw / 2).attr("y1", m.t).attr("y2", alto - m.b)
        .attr("stroke", "var(--acento)").attr("opacity", 0.35);
      // zona de clic
      svg.append("rect").attr("x", m.l).attr("y", m.t).attr("width", ancho - m.l - m.r).attr("height", alto - m.b - m.t)
        .attr("fill", "transparent").style("cursor", "pointer")
        .on("mousemove", (ev) => {
          const k = Math.max(0, Math.min(n - 1, Math.floor(x.invert(d3.pointer(ev)[0]))));
          App.tooltip.mostrar(ev, `<b>Árbol ${k + 1}</b><br>Suma ${App.fmtSigno(t.hojas[k], 2)} pts<br>Acumulado: ${App.fmt(acum[k + 1], 1)} pts<br><i>Clic para verlo</i>`);
        })
        .on("mouseleave", () => App.tooltip.ocultar())
        .on("click", (ev) => selector.elegir(Math.max(0, Math.min(n - 1, Math.floor(x.invert(d3.pointer(ev)[0]))))));
    }
  })());
})();
