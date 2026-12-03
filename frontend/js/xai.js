/* Sección XAI común (árbol, Random Forest, AdaBoost, gradient boosting y red neuronal).
 *
 *   const x = App.xai.crear(cont, { metodo, descripcion, importancia, notaImportancia });
 *   x.actualizar({ base, prediccion, variables: [{etq, aporte, valor}], etqBase });
 *
 * Tres pestañas:
 *   Waterfall   de la predicción base a la de este estudiante, sumando el aporte de cada variable
 *   Force plot  las variables que empujan la predicción hacia arriba y hacia abajo (hover: aporte y valor)
 *   Importancia importancia global de cada variable en el modelo (no depende del estudiante)
 */
(function () {
  "use strict";
  const el = (...a) => App.el(...a);
  const PESTANAS = [["waterfall", "Waterfall"], ["fuerza", "Force plot"], ["importancia", "Importancia de variables"]];
  let pestanaGlobal = "waterfall";
  try { pestanaGlobal = localStorage.getItem("paes-xai") || pestanaGlobal; } catch (e) { /* sin almacenamiento */ }

  function crear(cont, op) {
    const sec = el("section", { class: "tarjeta xai" });
    const barra = el("div", { class: "xai-pestanas", role: "tablist", "aria-label": "Explicación del modelo" });
    const cuerpo = el("div", { class: "xai-cuerpo", role: "tabpanel" });
    const nota = el("p", { class: "nota-metodo" });
    sec.append(el("div", { class: "fila-titulo" }, el("h2", {}, "Explicabilidad (XAI)"),
      el("span", { class: "chip chip-metodo" }, "Método: ", el("b", {}, op.metodo))), barra, cuerpo, nota);
    cont.append(sec);
    const botones = {};
    for (const [id, etq] of PESTANAS) {
      botones[id] = el("button", { role: "tab", onclick: () => { pestanaGlobal = id; guardar(); pintar(); } }, etq);
      barra.append(botones[id]);
    }
    let datos = null;
    function guardar() { try { localStorage.setItem("paes-xai", pestanaGlobal); } catch (e) { /* nada */ } }

    function pintar() {
      for (const [id] of PESTANAS) {
        botones[id].classList.toggle("activo", id === pestanaGlobal);
        botones[id].setAttribute("aria-selected", id === pestanaGlobal ? "true" : "false");
      }
      cuerpo.innerHTML = "";
      App.tooltip.ocultar();
      if (pestanaGlobal === "importancia") return importancia();
      if (!datos) return;
      if (pestanaGlobal === "waterfall") waterfall(); else fuerza();
    }

    /* ---------- waterfall ---------- */
    function waterfall() {
      const d = datos;
      const vars = d.variables.filter((f) => Math.abs(f.aporte) >= 0.05);
      const top = vars.slice(0, 12), resto = vars.slice(12);
      const items = top.map((f) => ({ etq: `${f.etq} = ${f.valor}`, v: f.aporte, tip: tipVar(f) }));
      if (resto.length) items.push({ etq: `Otras ${resto.length} variables`, v: d3.sum(resto, (f) => f.aporte) });
      const resid = d.prediccion - d.base - d3.sum(d.variables, (f) => f.aporte);
      if (Math.abs(resid) >= 0.05) items.push({ etq: "Diferencia no atribuida", v: resid,
        tip: "Error numérico de la aproximación del método: la suma de aportes no llega exactamente a la predicción." });
      const lienzo = el("div", { class: "lienzo", style: "border:none" });
      cuerpo.append(lienzo);
      App.cascada(lienzo, d.base, items, d.prediccion, { etqBase: d.etqBase, etqFinal: "Predicción" });
      nota.textContent = `Parte del valor base (${d.etqBase.toLowerCase()}: ${App.fmt(d.base, 1)} pts) y suma el aporte de cada variable hasta la ` +
        `predicción (${App.fmt(d.prediccion, 1)} pts), de mayor a menor efecto. ${op.descripcion || ""}`;
    }

    /* ---------- force plot ---------- */
    function fuerza() {
      const d = datos;
      const lienzo = el("div", { class: "lienzo", style: "border:none" });
      cuerpo.append(lienzo);
      const ancho = Math.max(lienzo.clientWidth || cuerpo.clientWidth || 700, 520), alto = 170;
      const m = { l: 16, r: 16 };
      const pos = d.variables.filter((f) => f.aporte > 0).sort((a, b) => b.aporte - a.aporte);
      const neg = d.variables.filter((f) => f.aporte < 0).sort((a, b) => a.aporte - b.aporte);
      const sp = d3.sum(pos, (f) => f.aporte), sn = -d3.sum(neg, (f) => f.aporte);
      const fx = d.base + sp - sn;            // = predicción (salvo residuo del método)
      const lo = Math.min(fx - sp, d.base), hi = Math.max(fx + sn, d.base);
      const pad = (hi - lo) * 0.04 || 1;
      const x = d3.scaleLinear().domain([lo - pad, hi + pad]).range([m.l, ancho - m.r]);
      const svg = d3.select(lienzo).append("svg").attr("viewBox", `0 0 ${ancho} ${alto}`).style("height", "auto");
      const yB = 62, hB = 26, punta = 7;
      svg.append("g").attr("transform", `translate(0,${yB + hB + 34})`).call(d3.axisBottom(x).ticks(8).tickFormat((v) => App.fmt(v)))
        .call((s) => s.selectAll("text").attr("class", "t3")).call((s) => s.selectAll("line,path").attr("stroke", "var(--borde)"));
      // segmentos: los positivos terminan en f(x) empujando a la derecha; los negativos empiezan en f(x) empujando a la izquierda
      const segs = [];
      let a = fx;
      for (const f of pos) { segs.push({ f, x0: a - f.aporte, x1: a, dir: 1 }); a -= f.aporte; }
      a = fx;
      for (const f of neg) { segs.push({ f, x0: a, x1: a - f.aporte, dir: -1 }); a -= f.aporte; }
      const flecha = (s) => {
        const x0 = x(s.x0), x1 = x(s.x1), w = x1 - x0, p = Math.min(punta, w * 0.6);
        const y0 = yB, y1 = yB + hB, ym = yB + hB / 2;
        return s.dir > 0
          ? `M${x0},${y0} L${x1 - p},${y0} L${x1},${ym} L${x1 - p},${y1} L${x0},${y1} L${x0 + p},${ym} Z`
          : `M${x1},${y0} L${x0 + p},${y0} L${x0},${ym} L${x0 + p},${y1} L${x1},${y1} L${x1 - p},${ym} Z`;
      };
      svg.append("g").selectAll("path").data(segs).join("path").attr("class", "flecha").attr("d", flecha)
        .attr("fill", (s) => (s.dir > 0 ? "var(--pos)" : "var(--neg)")).attr("stroke", "var(--panel)").attr("stroke-width", 1)
        .attr("opacity", 0.92).style("cursor", "default")
        .on("mousemove", function (ev, s) { d3.select(this).attr("opacity", 1).attr("stroke", "var(--texto)"); App.tooltip.mostrar(ev, tipVar(s.f)); })
        .on("mouseleave", function () { d3.select(this).attr("opacity", 0.92).attr("stroke", "var(--panel)"); App.tooltip.ocultar(); });
      // etiquetas de los segmentos anchos, alternando arriba/abajo
      const anchos = segs.filter((s) => x(s.x1) - x(s.x0) > 46);
      svg.append("g").selectAll("text").data(anchos).join("text")
        .attr("x", (s) => (x(s.x0) + x(s.x1)) / 2).attr("y", (s, i) => (i % 2 ? yB + hB + 16 : yB - 7))
        .attr("text-anchor", "middle").attr("class", "t2").style("font-size", "10.5px")
        .text((s) => recortar(`${s.f.etq} = ${s.f.valor}`, Math.max(8, Math.floor((x(s.x1) - x(s.x0)) / 5.6))));
      // marcas: valor base y f(x)
      const marca = (v, txt, arriba, color) => {
        svg.append("line").attr("x1", x(v)).attr("x2", x(v)).attr("y1", arriba ? 18 : yB).attr("y2", yB + hB + (arriba ? 0 : 30))
          .attr("stroke", color).attr("stroke-width", 1.5).attr("stroke-dasharray", arriba ? null : "3 2");
        svg.append("text").attr("x", x(v)).attr("y", arriba ? 13 : yB + hB + 30).attr("text-anchor", "middle")
          .style("font-size", "11.5px").style("font-weight", 700).attr("fill", color).text(txt);
      };
      marca(fx, `f(x) = ${App.fmt(d.prediccion, 1)}`, true, "var(--texto)");
      marca(d.base, `base ${App.fmt(d.base, 1)}`, false, "var(--texto-3)");
      svg.append("text").attr("x", x(fx) - 8).attr("y", 36).attr("text-anchor", "end").style("font-size", "10.5px")
        .attr("fill", "var(--pos)").text(`suben ${App.fmtSigno(sp, 1)} →`);
      svg.append("text").attr("x", x(fx) + 8).attr("y", 36).style("font-size", "10.5px").attr("fill", "var(--neg)")
        .text(`← bajan ${App.fmtSigno(-sn, 1)}`);
      nota.textContent = "Cada flecha es una variable y su ancho, cuántos puntos aporta. Las azules empujan la predicción hacia " +
        "arriba y las rojas hacia abajo; se equilibran en f(x). Pasa el cursor sobre una flecha para ver su valor y su aporte. " +
        (op.descripcion || "");
    }

    /* ---------- importancia global ---------- */
    function importancia() {
      const imp = (op.importancia || []).slice(0, 15);
      const max = d3.max(imp, (f) => f.valor) || 1;
      const lista = el("div", { class: "barras" });
      for (const f of imp) {
        const fila = el("div", { class: "barra-fila" }, el("span", { class: "etq", title: f.etq }, f.etq),
          el("span", { class: "barra-pista" }, el("span", { class: "b", style: `left:0;width:${(f.valor / max) * 100}%;background:var(--nodo)` })),
          el("span", { class: "num" }, App.fmt(f.valor * 100, 1) + "%"));
        fila.addEventListener("mousemove", (ev) => App.tooltip.mostrar(ev, `<b>${f.etq}</b><br>${App.fmt(f.valor * 100, 1)} % de la importancia` +
          (f.puntos != null ? `<br>|aporte| medio ${App.fmt(f.puntos, 1)} pts` : "")));
        fila.addEventListener("mouseleave", () => App.tooltip.ocultar());
        lista.append(fila);
      }
      cuerpo.append(lista);
      nota.textContent = (op.notaImportancia || "Importancia global en el entrenamiento: no depende del estudiante elegido.") +
        ` Se muestran las ${imp.length} variables más importantes.`;
    }

    function tipVar(f) {
      return `<b>${f.etq}</b><br>Valor: ${f.valor}<br>Aporte (${op.metodo.replace(/\s*\(.*\)/, "")}): ${App.fmtSigno(f.aporte, 2)} pts`;
    }
    const recortar = (t, n) => (t.length > n ? t.slice(0, n - 1) + "…" : t);

    pintar();
    return {
      actualizar(d) { datos = { etqBase: "Predicción base", ...d }; pintar(); },
      elemento: sec,
    };
  }

  App.xai = { crear };
})();
