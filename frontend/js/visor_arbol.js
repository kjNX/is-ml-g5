/* Visor de árboles reutilizable (árbol de decisión, árboles de Random Forest, AdaBoost y boosting).
 *
 *   const v = VisorArbol.crear(contenedor, { unidades: "puntaje" | "aporte", general: true, alto: 600 });
 *   v.cargar(arbol)              // arbol = {nodos, ruta, pasos, profundidad, hojas}
 *   v.ruta(ruta, pasos, nueva)   // actualiza solo la ruta (misma estructura)
 *
 * Disposiciones:
 *   espina    la ruta de la instancia en vertical y las ramas no tomadas como brotes a la izquierda
 *   explorar  árbol horizontal con la ruta y las ramas que el usuario abrió
 *   completo  todos los nodos en disposición radial (raíz al centro, hojas en el borde)
 */
(function () {
  "use strict";

  function crear(cont, opciones = {}) {
    const op = { unidades: "puntaje", general: true, alto: 600, ...opciones };
    let nodos = [], padre, hojasBajo, raiz, color, svg, g, zoom, capaAristas, capaNodos, icicle, icicleRects, pasosUl;
    let pasosTexto = {};
    const estado = { modo: "ruta", expandidos: new Set(), ruta: [], extra: new Set(), animando: null };
    const esAporte = op.unidades === "aporte";

    /* ---------- DOM ---------- */
    const raizDom = App.el("div", { style: "display:flex;flex-direction:column;gap:12px" });
    cont.append(raizDom);
    let general = null;
    if (op.general) {
      general = App.el("section", { class: "tarjeta" },
        App.el("div", { class: "fila-titulo" }, App.el("h2", {}, "Vista general: todas las hojas"),
          App.el("span", { class: "sutil" }, "Ancho = estudiantes que pasan por el nodo · clic para ir a ese nodo")));
      icicle = App.el("div", { class: "lienzo", style: "height:130px" });
      general.append(icicle);
      raizDom.append(general);
    }
    const rej = App.el("div", { class: "rejilla-2" });
    const izq = App.el("section", { class: "tarjeta", style: "display:flex;flex-direction:column;gap:8px" });
    const bRuta = boton("Solo la ruta", () => { estado.modo = "ruta"; estado.extra.clear(); redibujar(true, true); });
    const bCompleto = boton("Árbol completo", () => { estado.modo = "completo"; redibujar(true, true); });
    izq.append(App.el("div", { class: "herramientas" },
      boton("▶ Reproducir inferencia", () => animarRuta()), bRuta, boton("Abrir un nivel más", () => abrirNivel()), bCompleto,
      boton("Centrar en la hoja", () => centrar(estado.ruta.at(-1))),
      App.el("span", { class: "sutil" }, "Clic en una rama para abrirla · arrastra y usa la rueda para moverte")));
    const lienzo = App.el("div", { class: "lienzo", style: `height:${op.alto}px` });
    const leyenda = App.el("div", { class: "leyenda" });
    lienzo.append(leyenda);
    izq.append(lienzo);
    const der = App.el("section", { class: "tarjeta" },
      App.el("div", { class: "fila-titulo" }, App.el("h2", {}, "Ruta de la instancia")));
    pasosUl = App.el("ol", { class: "pasos" });
    der.append(pasosUl);
    rej.append(izq, der);
    raizDom.append(rej);

    svg = d3.select(lienzo).append("svg");
    g = svg.append("g");
    capaAristas = g.append("g").attr("fill", "none");
    capaNodos = g.append("g");
    zoom = d3.zoom().scaleExtent([0.05, 3]).on("zoom", (ev) => {
      g.attr("transform", ev.transform);
      capaNodos.selectAll("text").attr("display", ev.transform.k < 0.35 ? "none" : null);
    });
    svg.call(zoom).on("dblclick.zoom", null);

    function boton(txt, fn) { return App.el("button", { onclick: fn }, txt); }
    const fmtV = (v) => (esAporte ? App.fmtSigno(v, 2) : App.fmt(v));

    /* ---------- carga de un árbol ---------- */
    function cargar(arbol) {
      nodos = arbol.nodos;
      padre = new Int32Array(nodos.length).fill(-1);
      nodos.forEach((n) => { if (n.f !== undefined) { padre[n.l] = n.i; padre[n.r] = n.i; } });
      hojasBajo = new Int32Array(nodos.length);
      for (let i = nodos.length - 1; i >= 0; i--) {
        const n = nodos[i];
        hojasBajo[i] = n.f === undefined ? 1 : hojasBajo[n.l] + hojasBajo[n.r];
      }
      raiz = d3.hierarchy(nodos[0], (n) => (n.f !== undefined ? [nodos[n.l], nodos[n.r]] : null));
      if (esAporte) {
        const m = d3.max(nodos, (n) => Math.abs(n.v)) || 1;
        color = d3.scaleDiverging(d3.interpolateRgbBasis(["#c4453c", "#f1ece4", "#2f6fb3"])).domain([-m, 0, m]);
        leyenda.innerHTML = `Color = aporte de la hoja (puntos): <span style="color:#c4453c">−${App.fmt(m, 1)}</span> … 0 … ` +
          `<span style="color:#2f6fb3">+${App.fmt(m, 1)}</span>`;
      } else {
        color = App.colorPuntaje;
        leyenda.innerHTML = "Color = puntaje promedio del nodo: " + [450, 550, 650, 750, 850].map((v) =>
          `<span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:${App.colorPuntaje(v)};vertical-align:-1px"></span> ${v}`).join(" ");
      }
      estado.extra.clear();
      estado.dispAnterior = null;
      capaAristas.selectAll("*").remove();
      capaNodos.selectAll("*").remove();
      if (icicle) dibujarIcicle();
      ruta(arbol.ruta, arbol.pasos, true);
    }

    function ruta(r, pasos, nueva) {
      const cambio = r.join() !== estado.ruta.join();
      estado.ruta = r;
      pasosTexto = Object.fromEntries((pasos || []).map((p) => [p.nodo, p.valor]));
      if (nueva) estado.extra.clear();
      if (cambio || nueva || !estado.visible) redibujar(true, estado.modo !== "completo" || nueva);
      pintarPasos();
      if (icicle) pintarIcicle();
    }

    /* ---------- disposición ---------- */
    function disposicion() {
      if (estado.modo === "completo") return "completo";
      return estado.extra.size ? "explorar" : "espina";
    }
    function calcularExpandidos() {
      const s = new Set(estado.extra);
      if (estado.modo === "completo") { nodos.forEach((n) => s.add(n.i)); return s; }
      estado.ruta.forEach((i) => s.add(i));
      return s;
    }
    function abrirNivel() {
      if (estado.modo === "completo") { estado.modo = "ruta"; estado.expandidos = calcularExpandidos(); }
      const visibles = [];
      (function rec(d) {
        visibles.push(d);
        if (estado.expandidos.has(d.data.i) && d.children) d.children.forEach(rec);
      })(raiz);
      visibles.forEach((d) => { if (d.children && !estado.expandidos.has(d.data.i)) estado.extra.add(d.data.i); });
      redibujar(true, true);
    }

    const PASO = 56;
    function posicionar(visible, modo) {
      const enRuta = new Set(estado.ruta);
      if (modo === "espina") {
        visible.each((d) => { d.Y = d.depth * PASO; d.X = enRuta.has(d.data.i) ? 0 : -90; });
      } else if (modo === "explorar") {
        d3.tree().nodeSize([46, 250]).separation((a, b) => (a.parent === b.parent ? 1 : 1.3))(visible);
        visible.each((d) => { d.X = d.y; d.Y = d.x; });
      } else {
        const box = svg.node().getBoundingClientRect();
        const R = Math.max(160, Math.min(box.width, box.height) / 2 - 16);
        d3.cluster().size([2 * Math.PI, R]).separation(() => 1)(visible);
        visible.each((d) => { d.X = d.y * Math.cos(d.x - Math.PI / 2); d.Y = d.y * Math.sin(d.x - Math.PI / 2); });
      }
    }
    function generadorArista(modo) {
      if (modo === "completo") return d3.linkRadial().angle((d) => d.x).radius((d) => d.y);
      if (modo === "espina") return d3.linkVertical().x((d) => d.X).y((d) => d.Y);
      return d3.linkHorizontal().x((d) => d.X).y((d) => d.Y);
    }

    function redibujar(animar, ajustar) {
      if (!nodos.length) return;
      estado.expandidos = calcularExpandidos();
      const modo = disposicion();
      estado.disp = modo;
      bRuta.classList.toggle("activo", modo === "espina");
      bCompleto.classList.toggle("activo", modo === "completo");
      const visible = d3.hierarchy(nodos[0], (n) =>
        n.f !== undefined && estado.expandidos.has(n.i) ? [nodos[n.l], nodos[n.r]] : null);
      posicionar(visible, modo);
      const enRuta = new Set(estado.ruta);
      const dur = animar ? 450 : 0;
      const radio = d3.scaleSqrt().domain([0, nodos[0].n || 1]).range([2.5, modo === "completo" ? 5 : 11]);
      const cerrado = (d) => d.data.f !== undefined && !estado.expandidos.has(d.data.i);

      const enlaces = visible.links();
      const camino = generadorArista(modo);
      if (estado.dispAnterior !== modo) { capaAristas.selectAll("*").remove(); capaNodos.selectAll("*").remove(); }
      estado.dispAnterior = modo;
      const aristas = capaAristas.selectAll("path").data(enlaces, (d) => d.target.data.i);
      aristas.exit().remove();
      aristas.enter().append("path").attr("stroke", "var(--arista)").attr("d", camino).attr("opacity", 0)
        .merge(aristas)
        .classed("en-ruta", (d) => enRuta.has(d.target.data.i))
        .transition().duration(dur)
        .attr("opacity", 1).attr("d", camino)
        .attr("stroke", (d) => (enRuta.has(d.target.data.i) ? "var(--acento)" : "var(--arista)"))
        .attr("stroke-width", (d) => (enRuta.has(d.target.data.i) ? (modo === "completo" ? 2.5 : 3.5) : Math.max(0.6, radio(d.target.data.n) / 3)));
      capaAristas.selectAll("path.en-ruta").raise();

      const sel = capaNodos.selectAll("g.nodo").data(visible.descendants(), (d) => d.data.i);
      sel.exit().remove();
      const ent = sel.enter().append("g").attr("class", "nodo").style("cursor", "pointer")
        .attr("transform", (d) => `translate(${d.X},${d.Y})`)
        .on("click", (ev, d) => alternar(d.data))
        .on("mousemove", (ev, d) => App.tooltip.mostrar(ev, tooltipNodo(d.data)))
        .on("mouseleave", () => App.tooltip.ocultar());
      ent.append("circle");
      ent.append("text").attr("class", "l1").style("font-size", "12px");
      ent.append("text").attr("class", "l2 t3").style("font-size", "11px");

      const todos = ent.merge(sel);
      todos.transition().duration(dur).attr("transform", (d) => `translate(${d.X},${d.Y})`);
      todos.select("circle")
        .attr("r", (d) => (modo === "completo" && !enRuta.has(d.data.i) ? Math.min(3, radio(d.data.n)) : radio(d.data.n)))
        .attr("fill", (d) => color(d.data.v))
        .attr("stroke", (d) => (enRuta.has(d.data.i) ? "var(--acento)" : cerrado(d) ? "var(--texto-3)" : "var(--panel)"))
        .attr("stroke-width", (d) => (enRuta.has(d.data.i) ? 3 : modo === "completo" ? 0.3 : 1.5))
        .attr("stroke-dasharray", (d) => (cerrado(d) && !enRuta.has(d.data.i) ? "2 2" : null));
      todos.filter((d) => enRuta.has(d.data.i)).raise();

      const izquierda = (d) => modo === "espina" && !enRuta.has(d.data.i);
      const conTexto = modo !== "completo";
      const prefijo = esAporte ? "" : "x̄ ";
      todos.select("text.l1")
        .attr("x", (d) => (izquierda(d) ? -14 : 14)).attr("dy", "-0.25em")
        .attr("text-anchor", (d) => (izquierda(d) ? "end" : "start"))
        .text((d) => {
          if (!conTexto) return "";
          if (izquierda(d)) return `${d.data.i === nodos[d.parent.data.i].l ? "sí" : "no"} → ${prefijo}${fmtV(d.data.v)}`;
          return d.data.f !== undefined ? d.data.c.si + " ?" : `Hoja: ${fmtV(d.data.v)} pts`;
        })
        .style("font-weight", (d) => (enRuta.has(d.data.i) ? 600 : 400))
        .attr("fill", (d) => (enRuta.has(d.data.i) ? "var(--acento)" : null));
      todos.select("text.l2")
        .attr("x", (d) => (izquierda(d) ? -14 : 14)).attr("dy", "1.05em")
        .attr("text-anchor", (d) => (izquierda(d) ? "end" : "start"))
        .text((d) => {
          if (!conTexto) return "";
          if (izquierda(d)) return `n ${App.fmt(d.data.n)}` + (cerrado(d) ? ` · ${hojasBajo[d.data.i]} hojas` : "");
          return `${prefijo}${fmtV(d.data.v)} · n ${App.fmt(d.data.n)}` + (cerrado(d) ? ` · ${hojasBajo[d.data.i]} hojas ocultas` : "");
        });

      const etqDatos = !conTexto ? [] : modo === "espina" ? enlaces.filter((l) => enRuta.has(l.target.data.i)) : enlaces;
      const etq = capaAristas.selectAll("text.sino").data(etqDatos, (d) => d.target.data.i);
      etq.exit().remove();
      etq.enter().append("text").attr("class", "sino t3").style("font-size", "10px").attr("text-anchor", "middle")
        .merge(etq)
        .text((d) => (d.target.data.i === d.source.data.l ? "sí" : "no"))
        .attr("fill", (d) => (enRuta.has(d.target.data.i) ? "var(--acento)" : null))
        .transition().duration(dur)
        .attr("x", (d) => (modo === "espina" ? -9 : d.target.X - 30))
        .attr("y", (d) => (modo === "espina" ? (d.source.Y + d.target.Y) / 2 + 4 : d.target.Y - 5));

      if (ajustar) setTimeout(() => ajustarVista(visible, modo), animar ? 50 : 0);
      estado.visible = visible;
    }

    function alternar(n) {
      if (n.f === undefined || estado.ruta.includes(n.i)) { centrar(n.i); return; }
      if (estado.modo === "completo") { irANodo(n.i); return; }
      if (estado.expandidos.has(n.i)) {
        const quitar = (i) => { estado.extra.delete(i); if (nodos[i].f !== undefined) { quitar(nodos[i].l); quitar(nodos[i].r); } };
        quitar(n.i);
      } else estado.extra.add(n.i);
      redibujar(true, false);
      setTimeout(() => centrar(n.i), 60);
    }

    function centrar(i, visible) {
      visible = visible || estado.visible;
      const d = visible && visible.descendants().find((x) => x.data.i === i);
      if (!d) return;
      const box = svg.node().getBoundingClientRect();
      const k = estado.disp === "completo" ? 2 : estado.disp === "espina" ? 1 : 0.85;
      const fx = estado.disp === "explorar" ? 0.45 : 0.5;
      svg.transition().duration(600).call(zoom.transform,
        d3.zoomIdentity.translate(box.width * fx - d.X * k, box.height / 2 - d.Y * k).scale(k));
    }

    function ajustarVista(visible, modo) {
      const ds = visible.descendants();
      const [x0, x1] = d3.extent(ds, (d) => d.X), [y0, y1] = d3.extent(ds, (d) => d.Y);
      const box = svg.node().getBoundingClientRect();
      if (!box.width) return;
      const mIzq = modo === "espina" ? 150 : 20, mDer = modo === "completo" ? 20 : 300;
      let k = Math.min((box.width - mIzq - mDer) / (x1 - x0 + 1), (box.height - 50) / (y1 - y0 + 1), 1);
      if (modo === "explorar" && k < 0.4) return centrar(estado.ruta.at(-1), visible);
      k = Math.max(k, 0.3);
      const tx = mIzq - x0 * k + Math.max(0, (box.width - mIzq - mDer - (x1 - x0) * k) / 2);
      const ty = (box.height - (y1 - y0) * k) / 2 - y0 * k;
      svg.transition().duration(600).call(zoom.transform, d3.zoomIdentity.translate(tx, ty).scale(k));
    }

    function tooltipNodo(n) {
      let h = `<b>Nodo ${n.i}</b><br>${esAporte ? "Cobertura" : "Estudiantes"}: ${App.fmt(n.n)}<br>` +
        `${esAporte ? "Aporte (promedio de sus hojas)" : "Puntaje promedio"}: ${fmtV(n.v)}`;
      if (n.f !== undefined) h += `<br><br>Pregunta: <b>${n.c.si}</b><br>sí → nodo ${n.l} · no → nodo ${n.r}`;
      else h += `<br><br><b>Hoja</b>: ${esAporte ? "suma" : "predice"} ${fmtV(n.v)}`;
      return h;
    }

    /* ---------- icicle ---------- */
    function dibujarIcicle() {
      icicle.innerHTML = "";
      const ancho = icicle.clientWidth || 900, alto = 130;
      const h = d3.hierarchy(nodos[0], (n) => (n.f !== undefined ? [nodos[n.l], nodos[n.r]] : null))
        .sum((n) => (n.f === undefined ? Math.max(n.n, 1e-9) : 0));
      d3.partition().size([ancho, alto])(h);
      const s = d3.select(icicle).append("svg").attr("viewBox", `0 0 ${ancho} ${alto}`).attr("preserveAspectRatio", "none");
      icicleRects = s.selectAll("rect").data(h.descendants()).join("rect")
        .attr("x", (d) => d.x0).attr("y", (d) => d.y0)
        .attr("width", (d) => Math.max(0, d.x1 - d.x0)).attr("height", (d) => d.y1 - d.y0)
        .attr("fill", (d) => color(d.data.v)).attr("stroke", "var(--panel)").attr("stroke-width", 0.3)
        .style("cursor", "pointer")
        .on("mousemove", (ev, d) => App.tooltip.mostrar(ev, tooltipNodo(d.data)))
        .on("mouseleave", () => App.tooltip.ocultar())
        .on("click", (ev, d) => irANodo(d.data.i));
    }
    function pintarIcicle() {
      const enRuta = new Set(estado.ruta);
      icicleRects
        .attr("opacity", (d) => (enRuta.has(d.data.i) ? 1 : 0.55))
        .attr("stroke", (d) => (enRuta.has(d.data.i) ? "var(--acento)" : "var(--panel)"))
        .attr("stroke-width", (d) => (enRuta.has(d.data.i) ? 2.5 : 0.3));
      icicleRects.filter((d) => enRuta.has(d.data.i)).raise();
    }
    function irANodo(i) {
      const cambio = estado.modo === "completo";
      if (cambio) estado.modo = "ruta";
      if (!estado.ruta.includes(i)) {
        let k = padre[i];
        while (k >= 0) { if (!estado.ruta.includes(k)) estado.extra.add(k); k = padre[k]; }
        if (!estado.extra.size) estado.extra.add(padre[i]);
      }
      redibujar(true, cambio);
      if (cambio && estado.ruta.includes(i)) return;
      setTimeout(() => centrar(i), 60);
    }

    /* ---------- pasos ---------- */
    function pintarPasos() {
      pasosUl.innerHTML = "";
      estado.ruta.forEach((i, k) => {
        const n = nodos[i];
        let li;
        if (n.f !== undefined) {
          const fueSi = estado.ruta[k + 1] === n.l;
          li = App.el("li", { class: "paso" },
            App.el("span", { class: "num" }, String(k + 1)),
            App.el("div", {},
              App.el("div", { class: "cond" }, fueSi ? n.c.si : n.c.no),
              pasosTexto[i] != null ? App.el("div", { class: "det" }, `Valor: ${pasosTexto[i]}`) : null,
              App.el("div", { class: "det" }, `Nodo ${i}: ${App.fmt(n.n)} ${esAporte ? "de cobertura" : "estudiantes"}, ` +
                `${esAporte ? "aporte medio" : "promedio"} ${fmtV(n.v)}`)));
        } else {
          li = App.el("li", { class: "paso hoja" },
            App.el("span", { class: "num" }, "✓"),
            App.el("div", {},
              App.el("div", { class: "cond" }, esAporte ? `Hoja ${i}: este árbol suma ${fmtV(n.v)} pts` : `Hoja ${i}: predicción ${App.fmt(n.v, 1)} pts`),
              App.el("div", { class: "det" }, esAporte ? `Cobertura ${App.fmt(n.n)}` : `Promedio de ${App.fmt(n.n)} estudiantes de entrenamiento`)));
        }
        li.addEventListener("click", () => centrar(i));
        li.addEventListener("mouseenter", () => resaltar(i, true));
        li.addEventListener("mouseleave", () => resaltar(i, false));
        pasosUl.append(li);
      });
    }
    function resaltar(i, on) {
      capaNodos.selectAll("g.nodo").filter((d) => d.data.i === i).select("circle").attr("stroke-width", on ? 6 : 3);
    }

    function animarRuta() {
      if (estado.animando) clearInterval(estado.animando);
      const items = [...pasosUl.children];
      const r = estado.ruta;
      const aristas = capaAristas.selectAll("path.en-ruta");
      items.forEach((li) => li.classList.add("pendiente"));
      aristas.attr("stroke", "var(--arista)");
      capaNodos.selectAll("g.nodo").filter((d) => r.includes(d.data.i)).select("circle").attr("stroke", "var(--panel)");
      if (estado.disp !== "espina") centrar(0);
      let k = 0;
      estado.animando = setInterval(() => {
        const seguir = estado.disp !== "espina";
        if (k >= r.length) {
          clearInterval(estado.animando); estado.animando = null;
          if (seguir) setTimeout(() => centrar(r.at(-1)), 300);
          return;
        }
        const i = r[k];
        items[k] && items[k].classList.remove("pendiente");
        capaNodos.selectAll("g.nodo").filter((d) => d.data.i === i).select("circle")
          .attr("stroke", "var(--acento)")
          .transition().duration(180).attr("stroke-width", 7).transition().duration(220).attr("stroke-width", 3);
        aristas.filter((d) => d.target.data.i === i).attr("stroke", "var(--acento)");
        if (seguir && (k % 2 === 1 || k === r.length - 1)) centrar(i);
        k++;
      }, 420);
    }

    return { cargar, ruta, elemento: raizDom };
  }

  window.VisorArbol = { crear };
})();
