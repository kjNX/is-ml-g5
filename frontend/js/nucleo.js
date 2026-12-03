/* Núcleo del frontend: conexión con la API Flask, estado de la instancia, formulario y pestañas.
 *
 * Cada familia de modelos tiene una vista (js/vistas/*.js) registrada con App.vista(familia, {...}):
 *   montar(contenedor, est)  -> est = {id, nombre, familia, params, metricas_test, estructura}
 *   actualizar(resp, ctx)    -> resp = respuesta de POST /api/inferir; ctx = {inst, cambio}
 * Una vista que muestra árboles individuales pide uno con App.pedirArbol(k).
 */
(function () {
  "use strict";

  const API = (window.PAES_CONFIG && window.PAES_CONFIG.api) || "http://localhost:5000/api";
  const App = {
    api: API, vistas: {}, estimadores: [], esquema: null, estructuras: {},
    activo: null, vistaActiva: null,
    estado: { idx: 0, original: null, inst: null },
    _pedido: 0,
  };
  window.App = App;

  /* ---------- utilidades ---------- */
  App.fmt = (v, d = 0) => (v == null || isNaN(v) ? "–" : Number(v).toLocaleString("es-CL", {
    minimumFractionDigits: d, maximumFractionDigits: d,
  }));
  App.fmtSigno = (v, d = 0) => (v > 0 ? "+" : v < 0 ? "−" : "") + App.fmt(Math.abs(v), d);
  App.el = (tag, attrs = {}, ...hijos) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") e.className = v;
      else if (k === "html") e.innerHTML = v;
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
      else if (v !== false && v != null) e.setAttribute(k, v === true ? "" : v);
    }
    for (const h of hijos.flat()) if (h != null && h !== false) e.append(h.nodeType ? h : document.createTextNode(h));
    return e;
  };
  App.nombreVar = (v) => (App.esquema.variables.find((x) => x.id === v) || { nombre: v }).nombre;
  App.etiqueta = (v, valor) => {
    const e = App.esquema.etiquetas[v];
    return e && e[valor] ? e[valor] : String(valor);
  };
  App.colorPuntaje = d3.scaleSequential(d3.interpolateRgbBasis(["#3b4f8a", "#5e88b8", "#a9cbd6", "#f1d9a8", "#e59a52", "#b5462b"]))
    .domain([450, 850]).clamp(true);

  /* ---------- API ---------- */
  async function pedir(ruta, cuerpo) {
    const r = await fetch(API + ruta, cuerpo ? {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(cuerpo),
    } : undefined);
    const js = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(js.error || `HTTP ${r.status}`);
    return js;
  }
  App.pedir = pedir;

  App.estructura = async function (id) {
    if (!App.estructuras[id]) App.estructuras[id] = pedir(`/estimadores/${encodeURIComponent(id)}`);
    return App.estructuras[id];
  };

  /* Inferencia de la instancia actual con el estimador activo (descarta respuestas viejas) */
  App.inferir = async function (cambio) {
    const n = ++App._pedido;
    const est = App.activo;
    setCargando(true);
    try {
      const resp = await pedir("/inferir", { estimador: est.id, valores: valoresActuales(), comparar: true });
      if (n !== App._pedido || est !== App.activo) return;
      error(null);
      pintarPredicciones(resp);
      App.vistaActiva.actualizar(resp, { inst: App.estado.inst, cambio });
      sincronizarFormulario();
    } catch (e) {
      if (n === App._pedido) error(`No se pudo consultar la API (${API}): ${e.message}`);
    } finally {
      if (n === App._pedido) setCargando(false);
    }
  };

  App.pedirArbol = async function (k) {
    const resp = await pedir("/inferir", { estimador: App.activo.id, valores: valoresActuales(), arbol: k });
    return resp.arbol;
  };

  function valoresActuales() {
    const o = {};
    for (const v of App.esquema.variables) o[v.id] = App.estado.inst[v.id];
    return o;
  }

  let temporizador = null;
  function inferirPronto(cambio) {
    clearTimeout(temporizador);
    temporizador = setTimeout(() => App.inferir(cambio), cambio === "edicion" ? 120 : 0);
  }

  function setCargando(on) { document.body.classList.toggle("cargando", on); }
  function error(msg) {
    const b = document.getElementById("aviso");
    b.hidden = !msg;
    b.textContent = msg || "";
  }

  /* ---------- tooltip ---------- */
  const tip = document.getElementById("tooltip");
  App.tooltip = {
    mostrar(ev, html) {
      tip.innerHTML = html;
      tip.hidden = false;
      const w = tip.offsetWidth, h = tip.offsetHeight;
      let x = ev.clientX + 14, y = ev.clientY + 14;
      if (x + w > innerWidth - 8) x = ev.clientX - w - 14;
      if (y + h > innerHeight - 8) y = ev.clientY - h - 14;
      tip.style.left = x + "px";
      tip.style.top = y + "px";
    },
    ocultar() { tip.hidden = true; },
  };

  /* ---------- vistas y pestañas ---------- */
  App.vista = (familia, def) => (App.vistas[familia] = def);

  const FAMILIAS = [
    ["glm", "GLM"], ["lineal", "Lineales"], ["kernel", "Kernel"], ["arbol", "Árbol"],
    ["bosque", "Bagging"], ["adaboost", "Boosting adaptativo"], ["boosting", "Gradient boosting"], ["ann", "Red neuronal"],
  ];

  App.activar = async function (id) {
    const meta = App.estimadores.find((e) => e.id === id);
    if (!meta) return;
    App.activo = meta;
    App._dibujadoOculto = App.paginaActual !== "prediccion";   // se redibuja al volver (los anchos eran 0)
    document.querySelectorAll("#pestanas button[data-id]").forEach((b) => {
      b.classList.toggle("activo", b.dataset.id === id);
      b.setAttribute("aria-selected", b.dataset.id === id ? "true" : "false");
    });
    try { localStorage.setItem("paes-estimador", id); } catch (e) { /* sin almacenamiento */ }
    const vista = document.getElementById("vista");
    vista.innerHTML = "";
    vista.append(App.el("p", { class: "sutil" }, "Cargando modelo…"));
    try {
      const est = await App.estructura(id);
      if (App.activo !== meta) return;
      vista.innerHTML = "";
      App.vistaActiva = App.vistas[meta.familia];
      App.vistaActiva.montar(vista, est);
      App.inferir("instancia");
    } catch (e) {
      vista.innerHTML = "";
      error(`No se pudo cargar ${meta.nombre}: ${e.message}`);
    }
  };

  App.irAInstancia = function (idx) {
    const n = App.esquema.instancias.length;
    App.estado.idx = ((idx % n) + n) % n;
    App.estado.original = App.esquema.instancias[App.estado.idx];
    App.estado.inst = { ...App.estado.original };
    document.getElementById("sel-instancia").value = String(App.estado.idx);
    sincronizarFormulario();
    inferirPronto("instancia");
  };

  App.editar = function (variable, valor) {
    App.estado.inst[variable] = valor;
    // datos editados a mano: el puntaje real ya no corresponde (el selector pasa a "Personalizado")
    App.estado.inst._y = esEditada() ? null : App.estado.original._y;
    sincronizarFormulario();
    inferirPronto("edicion");
  };

  /* ---------- cabecera común de las vistas ---------- */
  App.cabecera = function (est, titulo, texto, chipsExtra = []) {
    const m = est.metricas_test || {};
    const params = Object.entries(est.params || {}).flatMap(([k, v]) =>
      v && typeof v === "object" && !Array.isArray(v) ? Object.entries(v) : [[k, v]]);
    const chips = [...chipsExtra,
      ...params.map(([k, v]) => [k, Array.isArray(v) ? v.join("·") : v]),
      ["RMSE test", App.fmt(m.rmse, 1)], ["MAE test", App.fmt(m.mae, 1)], ["R² test", App.fmt(m.r2, 3)],
      ["n train", App.fmt(est.n_train)]];
    return App.el("section", { class: "tarjeta cabecera-modelo" },
      App.el("div", {}, App.el("h3", {}, titulo || est.nombre), App.el("p", {}, texto)),
      App.el("div", { class: "chips" }, chips.map(([k, v]) => App.el("span", { class: "chip" }, k + " ", App.el("b", {}, String(v))))));
  };

  /* Barras divergentes (aportes positivos y negativos) */
  App.barras = function (items, fmt, onclick) {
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
  };

  /* Cascada: de un valor base a la predicción, sumando aportes por variable */
  App.cascada = function (cont, base, items, final, opciones = {}) {
    const n = items.length + 2, alto = 24 * n + 30, ancho = Math.max(cont.clientWidth || 600, 360);
    const m = { l: 170, r: 64, t: 6, b: 22 };
    const svg = d3.select(cont).append("svg").attr("viewBox", `0 0 ${ancho} ${alto}`).style("height", "auto");
    let acc = base;
    const filas = [{ etq: opciones.etqBase || "Punto de partida", ini: 0, fin: base, total: true }];
    for (const it of items) { filas.push({ etq: it.etq, ini: acc, fin: acc + it.v, v: it.v, tip: it.tip }); acc += it.v; }
    filas.push({ etq: opciones.etqFinal || "Predicción", ini: 0, fin: final, total: true, final: true });
    const ext = d3.extent(filas.flatMap((f) => (f.total ? [f.fin] : [f.ini, f.fin])));
    const x = d3.scaleLinear().domain([Math.min(ext[0], base) - 10, Math.max(ext[1], base) + 10]).nice().range([m.l, ancho - m.r]);
    const y = d3.scaleBand().domain(d3.range(filas.length)).range([m.t, alto - m.b]).padding(0.25);
    svg.append("g").attr("transform", `translate(0,${alto - m.b})`).call(d3.axisBottom(x).ticks(Math.max(3, Math.floor((ancho - m.l - m.r) / 80))).tickFormat((v) => App.fmt(v)))
      .call((s) => s.selectAll("text").attr("class", "t3")).call((s) => s.selectAll("line,path").attr("stroke", "var(--borde)"));
    const g = svg.append("g").selectAll("g").data(filas).join("g");
    g.append("rect").attr("x", (f) => (f.total ? x(x.domain()[0]) : x(Math.min(f.ini, f.fin))))
      .attr("width", (f) => Math.max(1.5, f.total ? x(f.fin) - x(x.domain()[0]) : Math.abs(x(f.fin) - x(f.ini))))
      .attr("y", (f, i) => y(i)).attr("height", y.bandwidth()).attr("rx", 3)
      .attr("fill", (f) => (f.final ? "var(--acento)" : f.total ? "var(--nodo)" : f.v >= 0 ? "var(--pos)" : "var(--neg)"))
      .on("mousemove", (ev, f) => f.tip && App.tooltip.mostrar(ev, f.tip)).on("mouseleave", () => App.tooltip.ocultar());
    g.append("text").attr("x", m.l - 8).attr("y", (f, i) => y(i) + y.bandwidth() / 2).attr("dy", "0.35em")
      .attr("text-anchor", "end").style("font-size", "11.5px").style("font-weight", (f) => (f.total ? 600 : 400))
      .text((f) => (f.etq.length > 26 ? f.etq.slice(0, 25) + "…" : f.etq));
    g.append("text").attr("x", (f) => x(Math.max(f.ini, f.fin)) + 5).attr("y", (f, i) => y(i) + y.bandwidth() / 2).attr("dy", "0.35em")
      .attr("class", "t2").style("font-size", "11px")
      .text((f) => (f.total ? App.fmt(f.fin, 1) : App.fmtSigno(f.v, 1)));
    // conectores
    svg.append("g").selectAll("line").data(filas.slice(0, -1)).join("line")
      .attr("x1", (f) => x(f.fin)).attr("x2", (f) => x(f.fin))
      .attr("y1", (f, i) => y(i) + y.bandwidth()).attr("y2", (f, i) => y(i + 1))
      .attr("stroke", "var(--texto-3)").attr("stroke-dasharray", "2 2");
    return svg;
  };

  /* ---------- predicciones de todos los modelos ---------- */
  function pintarPredicciones(resp) {
    const cont = document.getElementById("predicciones");
    cont.innerHTML = "";
    const y = App.estado.inst._y;
    if (y != null) {
      cont.append(App.el("div", { class: "pred-fila real" }, App.el("span", {}, "Puntaje real"),
        App.el("span", { class: "valor" }, App.fmt(y)), App.el("span", {})));
    }
    const preds = resp.predicciones || {};
    const filas = App.estimadores.map((e) => ({ e, p: preds[e.id] })).filter((f) => f.p != null);
    const lista = App.el("div", { class: "lista-pred" });
    for (const { e, p } of filas) {
      lista.append(App.el("button", {
        class: "pred-fila" + (e === App.activo ? " actual" : ""), onclick: () => App.activar(e.id), title: "Ver este modelo",
      }, App.el("span", {}, e.nombre), App.el("span", { class: "valor" }, App.fmt(p)),
      App.el("span", { class: "error", title: y != null ? "Predicción − real" : "" }, y != null ? App.fmtSigno(p - y) : "")));
    }
    cont.append(lista);
    if (esEditada()) cont.append(App.el("p", { class: "sutil" }, "Datos personalizados: no hay puntaje real de referencia."));
    if (resp.avisos && resp.avisos.length) cont.append(App.el("p", { class: "sutil" }, resp.avisos.join(" · ")));
  }

  function esEditada() {
    const o = App.estado.original, i = App.estado.inst;
    return App.esquema.variables.some((v) => String(o[v.id]) !== String(i[v.id]));
  }

  /* ---------- formulario ---------- */
  const GRUPOS = [
    ["Desempeño escolar", ["PTJE_NEM", "PTJE_RANKING", "PROMEDIO_NOTAS", "PORC_SUP_NOTAS", "RINDIO_PROCESO_ANTERIOR"]],
    ["Establecimiento", ["RBD", "DEPENDENCIA", "RAMA_EDUCACIONAL", "CODIGO_ENS", "CODIGO_REGION_EGRESO",
      "CODIGO_PROVINCIA_EGRESO", "CODIGO_COMUNA_EGRESO"]],
    ["Postulante", ["COD_SEXO", "EDAD", "ANIOS_DESDE_EGRESO", "INGRESO_PERCAPITA_GRUPO_FA", "RAZON_PRINCIPAL_PAES",
      "CODIGO_REGION_DOMICILIO", "CODIGO_PROVINCIA_DOMICILIO", "CODIGO_COMUNA_DOMICILIO"]],
  ];
  /* Ajustes por variable: paso del control, enteros y unidades */
  const AJUSTES = {
    EDAD: { paso: 1, entero: true, sufijo: "años" },
    ANIOS_DESDE_EGRESO: { paso: 1, entero: true, max: 40 },
    PORC_SUP_NOTAS: { paso: 10, min: 10, max: 100, sufijo: "%" },
    INGRESO_PERCAPITA_GRUPO_FA: { paso: 1, entero: true, marcas: true },
    PTJE_NEM: { paso: 1, entero: true }, PTJE_RANKING: { paso: 1, entero: true },
    PROMEDIO_NOTAS: { paso: 0.1 },
  };
  const RADIOS = 6;     // categorías con hasta 6 opciones: botones de opción
  const MUCHAS = 40;    // más de 40 opciones: campo de búsqueda
  const controles = {};

  function construirFormulario() {
    const form = document.getElementById("formulario");
    form.innerHTML = "";
    const usados = new Set();
    for (const [titulo, vars] of GRUPOS) {
      const fs = App.el("fieldset", {}, App.el("legend", {}, titulo));
      for (const v of vars) { const c = campo(v); if (c) { fs.append(c); usados.add(v); } }
      form.append(fs);
    }
    const resto = App.esquema.variables.filter((v) => !usados.has(v.id));
    if (resto.length) {
      const fs = App.el("fieldset", {}, App.el("legend", {}, "Otras"));
      resto.forEach((v) => fs.append(campo(v.id)));
      form.append(fs);
    }
  }

  function textoOpcion(v, c) {
    const e = App.etiqueta(v, c);
    return e === String(c) ? String(c) : `${c} · ${e}`;
  }

  function campo(id) {
    const info = App.esquema.variables.find((v) => v.id === id);
    if (!info) return null;
    const cid = "f-" + id;
    const aj = AJUSTES[id] || {};
    const fila = App.el("div", { class: "campo", "data-var": id }, App.el("label", { for: cid }, info.nombre));
    const control = App.el("div", { class: "control" });
    fila.append(control);
    const radios = (opciones, aNumero) => {
      // grupo de botones de opción (segmentado)
      fila.classList.add("campo-radios");
      fila.querySelector("label").removeAttribute("for");
      const grupo = App.el("div", { class: "radios", role: "radiogroup", "aria-label": info.nombre });
      const inputs = opciones.map(([valor, texto]) => {
        const inp = App.el("input", { type: "radio", name: cid, value: valor });
        inp.addEventListener("change", () => inp.checked && App.editar(id, aNumero ? Number(valor) : valor));
        grupo.append(App.el("label", { class: "radio" }, inp, App.el("span", {}, texto)));
        return inp;
      });
      control.append(grupo);
      controles[id] = { fijar: (v) => inputs.forEach((i) => (i.checked = String(aNumero ? Math.round(v) : v) === i.value)), fila };
    };
    if (info.tipo === "num") {
      if (info.min === 0 && info.max === 1) {
        radios([["1", "Sí"], ["0", "No"]], true);
      } else {
        const min = aj.min ?? info.min, max = aj.max ?? info.max, paso = aj.paso ?? info.paso;
        const redondear = (v) => {
          const r = Math.round((Number(v) - (aj.paso === 10 ? 0 : 0)) / paso) * paso;
          return Math.min(max, Math.max(min, aj.entero ? Math.round(r) : Number(r.toFixed(4))));
        };
        const rango = App.el("input", { type: "range", min, max, step: paso, "aria-label": info.nombre });
        const num = App.el("input", { type: "number", id: cid, min, max, step: paso, inputmode: aj.entero ? "numeric" : "decimal" });
        rango.addEventListener("input", () => { num.value = rango.value; App.editar(id, Number(rango.value)); });
        num.addEventListener("change", () => { const v = redondear(num.value); num.value = v; rango.value = v; App.editar(id, v); });
        control.append(rango, num);
        if (aj.sufijo) control.append(App.el("span", { class: "sufijo" }, aj.sufijo));
        // muestra el valor con el paso del control (p. ej. la edad 18,75 del dato original se ve como 19)
        controles[id] = { fijar: (v) => { const d = aj.entero ? Math.round(v) : v; rango.value = d; num.value = d; }, fila };
      }
    } else if (info.opciones.length <= RADIOS) {
      radios(info.opciones.map(([c]) => [c, App.etiqueta(id, c)]), false);
    } else if (info.opciones.length > MUCHAS) {
      const lista = App.el("datalist", { id: cid + "-l" });
      for (const [c] of info.opciones) lista.append(App.el("option", { value: textoOpcion(id, c) }));
      const inp = App.el("input", { type: "search", id: cid, list: cid + "-l", placeholder: "Busca por código o nombre" });
      const nota = App.el("div", { class: "nota" });
      inp.addEventListener("change", () => App.editar(id, inp.value.split(" · ")[0].trim()));
      inp.addEventListener("focus", () => inp.select());
      control.append(inp, lista);
      fila.append(nota);
      controles[id] = {
        fijar: (v) => {
          inp.value = textoOpcion(id, v);
          nota.textContent = info.opciones.some(([c]) => c === v) ? "" : "Código no visto en entrenamiento: se usa la media global.";
        }, fila,
      };
    } else {
      const sel = App.el("select", { id: cid });
      for (const [c, n] of info.opciones) sel.append(App.el("option", { value: c }, `${textoOpcion(id, c)}  (${App.fmt(n)})`));
      sel.addEventListener("change", () => App.editar(id, sel.value));
      control.append(sel);
      controles[id] = { fijar: (v) => (sel.value = v), fila };
    }
    return fila;
  }

  /* ---------- estudiantes de ejemplo ---------- */
  function construirEjemplos() {
    const cont = document.getElementById("ejemplos");
    cont.innerHTML = "";
    for (const e of App.esquema.ejemplos || []) {
      cont.append(App.el("button", { class: "ejemplo", "data-idx": e.idx, title: e.detalle, onclick: () => App.irAInstancia(e.idx) },
        App.el("span", { class: "ej-tit" }, e.titulo), App.el("span", { class: "ej-det" }, e.detalle)));
    }
  }

  function sincronizarFormulario() {
    const o = App.estado.original, i = App.estado.inst;
    for (const [v, c] of Object.entries(controles)) {
      const act = document.activeElement;
      if (act && c.fila.contains(act) && !["range", "radio"].includes(act.type)) continue;
      c.fijar(i[v]);
      c.fila.classList.toggle("editado", String(o[v]) !== String(i[v]));
    }
    const editada = esEditada();
    document.getElementById("btn-restablecer").hidden = !editada;
    const sel = document.getElementById("sel-instancia");
    const pers = sel.querySelector('option[value="personalizado"]');
    pers.hidden = !editada;
    sel.value = editada ? "personalizado" : String(App.estado.idx);
    document.querySelectorAll("#ejemplos .ejemplo").forEach((b) =>
      b.classList.toggle("elegido", !editada && Number(b.dataset.idx) === App.estado.idx));
  }

  /* ---------- cajones laterales: formularios que se abren arrastrando desde el borde izquierdo ---------- */
  const Cajon = {
    abierto: false,
    iniciar() {
      let abierto = false;
      try { abierto = localStorage.getItem("paes-cajon") === "abierto"; } catch (e) { /* sin almacenamiento */ }
      document.querySelectorAll(".asa-cajon").forEach((b) => b.addEventListener("click", () => Cajon.alternar()));
      document.querySelectorAll(".cerrar-cajon").forEach((b) => b.addEventListener("click", () => Cajon.fijar(false)));
      document.getElementById("velo").addEventListener("click", () => Cajon.fijar(false));
      document.addEventListener("keydown", (ev) => { if (ev.key === "Escape" && Cajon.abierto) Cajon.fijar(false); });
      // arrastre: desde el borde izquierdo hacia la derecha abre; sobre el cajón hacia la izquierda cierra
      let ini = null;
      document.addEventListener("pointerdown", (ev) => {
        const cajon = ev.target.closest && ev.target.closest(".lateral");
        const borde = ev.clientX <= 24 && !cajon;
        if (borde || (Cajon.abierto && cajon && !ev.target.closest("input,select,button,label,textarea"))) {
          ini = { x: ev.clientX, y: ev.clientY, abrir: !Cajon.abierto };
        }
      });
      document.addEventListener("pointermove", (ev) => {
        if (!ini) return;
        const dx = ev.clientX - ini.x, dy = Math.abs(ev.clientY - ini.y);
        if (dy > 60 && dy > Math.abs(dx)) { ini = null; return; }
        if (ini.abrir && dx > 50) { Cajon.fijar(true); ini = null; }
        else if (!ini.abrir && dx < -50) { Cajon.fijar(false); ini = null; }
      });
      ["pointerup", "pointercancel"].forEach((t) => document.addEventListener(t, () => (ini = null)));
      Cajon.fijar(abierto, true);
    },
    alternar() { Cajon.fijar(!Cajon.abierto); },
    fijar(on, inicial) {
      Cajon.abierto = on;
      document.body.classList.toggle("cajon-abierto", on);
      document.querySelectorAll(".asa-cajon").forEach((b) => b.setAttribute("aria-expanded", on ? "true" : "false"));
      if (!inicial) { try { localStorage.setItem("paes-cajon", on ? "abierto" : "cerrado"); } catch (e) { /* nada */ } }
      App.tooltip.ocultar();
    },
  };
  App.Cajon = Cajon;

  /* ---------- páginas: #prediccion (por defecto) y #optimizacion ---------- */
  const PAGINAS = ["prediccion", "optimizacion"];
  App.paginaActual = null;
  function mostrarPagina() {
    const pedida = location.hash.replace("#", "");
    const nombre = PAGINAS.includes(pedida) ? pedida : "prediccion";
    App.paginaActual = nombre;
    for (const p of PAGINAS) document.getElementById("pagina-" + p).hidden = p !== nombre;
    document.querySelectorAll("#paginas a").forEach((a) => {
      const activa = a.dataset.pagina === nombre;
      a.classList.toggle("activo", activa);
      if (activa) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
    });
    App.tooltip.ocultar();
    if (nombre === "optimizacion" && App.Optimizacion) App.Optimizacion.mostrar();
    if (nombre === "prediccion" && App._dibujadoOculto && App.activo) App.activar(App.activo.id);
  }
  App.error = error;

  /* ---------- arranque ---------- */
  App.iniciar = async function () {
    document.getElementById("api-url").textContent = API;
    window.addEventListener("hashchange", mostrarPagina);
    Cajon.iniciar();
    mostrarPagina();
    try {
      const [esq, est] = await Promise.all([pedir("/variables"), pedir("/estimadores")]);
      App.esquema = esq;
      App.estimadores = est.estimadores.filter((e) => App.vistas[e.familia]);
    } catch (e) {
      error(`No se pudo conectar con la API en ${API} (${e.message}). Revisa que el backend esté corriendo y la URL en js/config.js.`);
      return;
    }
    const nav = document.getElementById("pestanas");
    for (const [fam, etq] of FAMILIAS) {
      const ests = App.estimadores.filter((e) => e.familia === fam);
      if (!ests.length) continue;
      nav.append(App.el("div", { class: "grupo-pestanas" }, App.el("span", { class: "fam" }, etq),
        ests.map((e) => App.el("button", { "data-id": e.id, role: "tab", onclick: () => App.activar(e.id) }, e.nombre))));
    }
    const sel = document.getElementById("sel-instancia");
    sel.append(App.el("option", { value: "personalizado", hidden: true }, "Personalizado (datos editados)"));
    App.esquema.instancias.forEach((ins, k) => {
      sel.append(App.el("option", { value: k }, `#${k + 1} · real ${App.fmt(ins._y)} · NEM ${App.fmt(ins.PTJE_NEM)}`));
    });
    sel.addEventListener("change", () => { if (sel.value !== "personalizado") App.irAInstancia(Number(sel.value)); });
    construirEjemplos();
    document.getElementById("btn-ant").onclick = () => App.irAInstancia(App.estado.idx - 1);
    document.getElementById("btn-sig").onclick = () => App.irAInstancia(App.estado.idx + 1);
    document.getElementById("btn-azar").onclick = () => App.irAInstancia(Math.floor(Math.random() * App.esquema.instancias.length));
    document.getElementById("btn-restablecer").onclick = () => App.irAInstancia(App.estado.idx);
    document.getElementById("info-muestra").textContent = `o uno de los ${App.esquema.instancias.length} estudiantes de test`;
    construirFormulario();
    App.estado.idx = (App.esquema.ejemplos && App.esquema.ejemplos.length) ? App.esquema.ejemplos[Math.floor(App.esquema.ejemplos.length / 2)].idx : 0;
    App.estado.original = App.esquema.instancias[App.estado.idx];
    App.estado.inst = { ...App.estado.original };
    sincronizarFormulario();
    let id = "arbol";
    try { id = localStorage.getItem("paes-estimador") || id; } catch (e) { /* sin almacenamiento */ }
    App.activar(App.estimadores.some((e) => e.id === id) ? id : App.estimadores[0].id);
  };
})();
