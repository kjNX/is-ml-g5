"""Convierte los árboles de sklearn, XGBoost, LightGBM y CatBoost a un formato común.

Nodo interno: {"i", "f" (columna), "t" (umbral), "op" ("<=" o "<"), "l" (se cumple), "r", "v", "n", "c"}
Hoja:         {"i", "v", "n"}

"v" es el valor del nodo: el puntaje promedio en árboles de regresión simples (DT, RF, AdaBoost) o el
aporte (en puntos) de la hoja en boosting, y "n" la cantidad de estudiantes (o la cobertura) que pasa por él.
"""
from __future__ import annotations

import json
import os
import tempfile

import numpy as np


def recorrer(nodos: list[dict], x) -> list[int]:
    """Ruta de la raíz a la hoja para el vector preprocesado x."""
    i, ruta = 0, [0]
    while "f" in nodos[i]:
        n = nodos[i]
        cumple = x[n["f"]] <= n["t"] if n["op"] == "<=" else x[n["f"]] < n["t"]
        i = n["l"] if cumple else n["r"]
        ruta.append(i)
    return ruta


def describir(nodos: list[dict], cols) -> list[dict]:
    for n in nodos:
        if "f" in n:
            n["c"] = cols.corte(n["f"], n["t"], n["op"])
    return nodos


def resumen(nodos: list[dict]) -> dict:
    prof = {0: 0}
    for n in nodos:
        if "f" in n:
            prof[n["l"]] = prof[n["r"]] = prof[n["i"]] + 1
    return {"profundidad": max(prof.values()), "hojas": sum("f" not in n for n in nodos), "n_nodos": len(nodos)}


# ---------------------------------------------------------------- sklearn
def desde_sklearn(tree) -> list[dict]:
    t = tree.tree_
    nodos = []
    for i in range(t.node_count):
        n = {"i": i, "v": round(float(t.value[i][0][0]), 3), "n": int(t.n_node_samples[i])}
        if t.children_left[i] != -1:
            n.update(f=int(t.feature[i]), t=float(t.threshold[i]), op="<=",
                     l=int(t.children_left[i]), r=int(t.children_right[i]))
        nodos.append(n)
    return nodos


# ---------------------------------------------------------------- XGBoost
def xgboost_todos(booster) -> list[list[dict]]:
    nombres = booster.feature_names
    arboles = []
    for d in booster.get_dump(dump_format="json", with_stats=True):
        raiz = json.loads(d)
        plano = {}

        def visitar(n):
            plano[n["nodeid"]] = n
            for h in n.get("children", []):
                visitar(h)
        visitar(raiz)
        # se renumera en orden de recorrido para que la raíz sea 0
        orden, ids = [], {}

        def dfs(nid):
            ids[nid] = len(orden)
            orden.append(nid)
            n = plano[nid]
            if "children" in n:
                dfs(n["yes"])
                dfs(n["no"])
        dfs(raiz["nodeid"])
        nodos = []
        for nid in orden:
            n = plano[nid]
            if "leaf" in n:
                nodos.append({"i": ids[nid], "v": float(n["leaf"]), "n": float(n.get("cover", 0))})
            else:
                s = n["split"]
                f = nombres.index(s) if nombres and s in nombres else int(s.lstrip("f"))
                nodos.append({"i": ids[nid], "f": f, "t": float(np.float32(n["split_condition"])), "op": "<",
                              "l": ids[n["yes"]], "r": ids[n["no"]], "n": float(n.get("cover", 0))})
        _valores_internos(nodos)
        arboles.append(nodos)
    return arboles


# ---------------------------------------------------------------- LightGBM
def lightgbm_todos(booster) -> list[list[dict]]:
    arboles = []
    for info in booster.dump_model()["tree_info"]:
        nodos = []

        def dfs(n):
            i = len(nodos)
            nodos.append(None)
            if "split_index" in n:
                assert n.get("decision_type", "<=") == "<=", "solo se soportan cortes numéricos"
                l = dfs(n["left_child"])
                r = dfs(n["right_child"])
                nodos[i] = {"i": i, "f": int(n["split_feature"]), "t": float(n["threshold"]), "op": "<=",
                            "l": l, "r": r, "v": float(n.get("internal_value", 0)), "n": float(n.get("internal_count", 0))}
            else:
                nodos[i] = {"i": i, "v": float(n["leaf_value"]), "n": float(n.get("leaf_count", 0))}
            return i
        dfs(info["tree_structure"])
        arboles.append(nodos)
    return arboles


# ---------------------------------------------------------------- CatBoost
def catboost_json(modelo) -> dict:
    fd, ruta = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    try:
        modelo.save_model(ruta, format="json")
        with open(ruta) as fh:
            return json.load(fh)
    finally:
        os.remove(ruta)


def catboost_todos(modelo) -> tuple[list[list[dict]], float]:
    """CatBoost usa árboles simétricos (oblivious): todos los nodos de un nivel hacen la misma pregunta.
    Se expanden a un árbol binario completo para dibujarlos igual que los demás."""
    fd, ruta = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    try:
        modelo.save_model(ruta, format="json")
        js = json.load(open(ruta))
    finally:
        os.remove(ruta)
    flat = {f["feature_index"]: f["flat_feature_index"] for f in js["features_info"].get("float_features", [])}
    escala, sesgo = js.get("scale_and_bias", [1.0, [0.0]])
    sesgo = sesgo[0] if isinstance(sesgo, list) else sesgo
    arboles = []
    for t in js["oblivious_trees"]:
        splits = t.get("splits", [])
        D = len(splits)
        hojas = np.array(t["leaf_values"], dtype=float) * escala
        pesos = np.array(t.get("leaf_weights", [1.0] * len(hojas)), dtype=float)
        nodos = []

        def construir(nivel, bits):
            i = len(nodos)
            nodos.append(None)
            if nivel == D:
                nodos[i] = {"i": i, "v": float(hojas[bits]), "n": float(pesos[bits])}
                return i
            s = splits[nivel]
            # bit `nivel` = 1 cuando x > borde: "no se cumple" (rama derecha)
            l = construir(nivel + 1, bits)
            r = construir(nivel + 1, bits | (1 << nivel))
            nodos[i] = {"i": i, "f": int(flat[s["float_feature_index"]]), "t": float(s["border"]), "op": "<=",
                        "l": l, "r": r}
            return i
        construir(0, 0)
        _valores_internos(nodos)
        arboles.append(nodos)
    return arboles, float(sesgo)


def _valores_internos(nodos):
    """Valor de nodos internos = promedio de sus hojas ponderado por cobertura."""
    def calc(i):
        n = nodos[i]
        if "f" not in n:
            return n["v"] * max(n["n"], 1e-12), max(n["n"], 1e-12)
        sl, wl = calc(n["l"])
        sr, wr = calc(n["r"])
        n["n"] = n.get("n") or (wl + wr)
        n["v"] = (sl + sr) / (wl + wr)
        return sl + sr, wl + wr
    calc(0)
