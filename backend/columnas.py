"""Traduce las columnas del preprocesador (ColumnTransformer) a texto legible.

Después del preprocesamiento cada modelo ve un vector de columnas: numéricas estandarizadas,
one-hot de las categóricas de baja cardinalidad y target encoding (estandarizado) de las de alta
cardinalidad. Esta clase permite volver a las unidades originales para explicar un corte
("Puntaje NEM ≤ 805") o el valor de una instancia ("Colegio X: media M1 codificada 569").
"""
from __future__ import annotations

import numpy as np


def _afin(scaler, n):
    """(media, escala) por columna de un escalador afín (Standard, MinMax, MaxAbs, Robust): x = z·escala + media."""
    if scaler is None:
        return np.zeros(n), np.ones(n)
    cero = scaler.inverse_transform(np.zeros((1, n)))[0]
    uno = scaler.inverse_transform(np.ones((1, n)))[0]
    return cero.astype(float), (uno - cero).astype(float)


def _partes(obj):
    """Transformer de una rama del ColumnTransformer -> (codificador o escalador, escalador posterior)."""
    if obj == "passthrough":
        return None, None
    if obj.__class__.__name__ == "Pipeline":
        pasos = [p for _, p in obj.steps if p is not None and p != "passthrough"]
        primero, ultimo = pasos[0], pasos[-1]
        return primero, (ultimo if len(pasos) > 1 else None)
    return obj, None


class Columnas:
    """Funciona con cualquier ColumnTransformer cuyas ramas sean OneHotEncoder, TargetEncoder (opcionalmente
    seguido de un escalador), un escalador afín o "passthrough" (incluido remainder). Las columnas de salida se
    ubican con output_indices_, así que no importa si los nombres llevan prefijo ("ohe__", "scaler__"...)."""

    def __init__(self, pre, esquema: dict):
        self.esquema = esquema
        self.nombres_var = {v["id"]: v["nombre"] for v in esquema["variables"]}
        self.etiquetas = esquema.get("etiquetas", {})
        self.nombres = list(pre.get_feature_names_out())
        self.columnas: list[dict] = [None] * len(self.nombres)
        self.variables: dict[str, dict] = {}
        entrada = list(pre.feature_names_in_)

        for nombre_tr, obj, cols in pre.transformers_:
            sl = pre.output_indices_.get(nombre_tr, slice(0, 0))
            if obj == "drop" or sl.stop <= sl.start:
                continue
            cols = [entrada[c] if isinstance(c, (int, np.integer)) else c for c in cols]
            base = sl.start
            enc, sc = _partes(obj)
            tipo = enc.__class__.__name__ if enc is not None else "passthrough"

            if tipo == "OneHotEncoder":
                locales = list(enc.get_feature_names_out(cols))
                idx = {n: base + k for k, n in enumerate(locales)}
                infrecuentes = getattr(enc, "infrequent_categories_", [None] * len(cols))
                for j, v in enumerate(cols):
                    inf = infrecuentes[j]
                    infreq = set(map(str, inf)) if inf is not None else set()
                    col_inf = idx.get(f"{v}_infrequent_sklearn")
                    mapa = {}
                    for c in map(str, enc.categories_[j]):
                        if c in infreq:
                            mapa[c] = col_inf
                        elif f"{v}_{c}" in idx:
                            mapa[c] = idx[f"{v}_{c}"]
                            self.columnas[idx[f"{v}_{c}"]] = {"var": v, "tipo": "onehot", "cat": c}
                        else:   # categoría eliminada por drop=
                            mapa[c] = None
                    if col_inf is not None:
                        self.columnas[col_inf] = {"var": v, "tipo": "onehot", "cat": None, "cats": sorted(infreq)}
                    self.variables[v] = {"tipo": "onehot", "mapa": mapa, "defecto": col_inf}
            elif tipo == "TargetEncoder":
                medias, escalas = _afin(sc, len(cols))
                for j, v in enumerate(cols):
                    self.columnas[base + j] = {"var": v, "tipo": "target"}
                    self.variables[v] = {
                        "tipo": "target", "col": base + j, "media": float(medias[j]), "escala": float(escalas[j]),
                        "codificacion": {str(c): float(e) for c, e in zip(enc.categories_[j], enc.encodings_[j])},
                        "defecto": float(enc.target_mean_),
                    }
            else:   # escalador afín o passthrough: variables numéricas
                medias, escalas = _afin(enc if tipo != "passthrough" else None, len(cols))
                for j, v in enumerate(cols):
                    self.columnas[base + j] = {"var": v, "tipo": "num"}
                    self.variables[v] = {"tipo": "num", "col": base + j, "media": float(medias[j]),
                                         "escala": float(escalas[j])}
        assert all(c is not None for c in self.columnas), "columna del preprocesador sin describir"
        for c in self.columnas:
            c["etq"] = self._etiqueta(c)

    @classmethod
    def crudas(cls, variables: list[str], esquema: dict):
        """Una columna por variable original (modelos sin preprocesador, como CatBoost con categóricas nativas)."""
        self = cls.__new__(cls)
        self.esquema = esquema
        self.nombres_var = {v["id"]: v["nombre"] for v in esquema["variables"]}
        self.etiquetas = esquema.get("etiquetas", {})
        tipos = {v["id"]: v["tipo"] for v in esquema["variables"]}
        self.nombres = list(variables)
        self.columnas = [{"var": v, "tipo": "cruda_" + tipos.get(v, "num")} for v in variables]
        self.variables = {v: {"tipo": "cruda", "col": i} for i, v in enumerate(variables)}
        for c in self.columnas:
            c["etq"] = self.nombre_var(c["var"])
        return self

    # ------------------------------------------------------------------ textos
    def nombre_var(self, v: str) -> str:
        return self.nombres_var.get(v, v)

    def etiqueta_valor(self, v: str, valor) -> str:
        return self.etiquetas.get(v, {}).get(str(valor), str(valor))

    def _etiqueta(self, c: dict) -> str:
        n = self.nombre_var(c["var"])
        if c["tipo"] == "onehot":
            return f"{n} = " + (self.etiqueta_valor(c["var"], c["cat"]) if c["cat"] is not None else "poco frecuente")
        if c["tipo"] == "target":
            return f"{n} (media M1 codificada)"
        return n

    def valor_legible(self, v: str, valor) -> str:
        info = next((x for x in self.esquema["variables"] if x["id"] == v), None)
        if info and info["tipo"] == "cat":
            e = self.etiqueta_valor(v, valor)
            return e if e == str(valor) else f"{e} ({valor})"
        return f"{float(valor):.4g}"

    def valor_en_columna(self, i: int, valores: dict) -> str:
        """Cómo ve la columna i a la instancia, en unidades originales."""
        c = self.columnas[i]
        v = c["var"]
        if c["tipo"].startswith("cruda"):
            return self.valor_legible(v, valores[v])
        if c["tipo"] == "target":
            info = self.variables[v]
            enc = info["codificacion"].get(str(valores[v]), info["defecto"])
            return f"{self.etiqueta_valor(v, valores[v])}: media codificada {enc:.0f}"
        return self.valor_legible(v, valores[v])

    def original(self, i: int, z: float) -> float:
        """Valor estandarizado -> unidades originales (num y target)."""
        info = self.variables[self.columnas[i]["var"]]
        return z * info["escala"] + info["media"]

    def corte(self, i: int, umbral: float, op: str = "<=") -> dict:
        """Condición de un nodo. "si" describe la rama izquierda (se cumple x op umbral)."""
        c = self.columnas[i]
        n = self.nombre_var(c["var"])
        le, gt = ("≤", ">") if op == "<=" else ("<", "≥")
        if c["tipo"] == "num":
            u = self.original(i, umbral)
            return {"var": c["var"], "si": f"{n} {le} {u:.4g}", "no": f"{n} {gt} {u:.4g}"}
        if c["tipo"] == "target":
            u = self.original(i, umbral)
            return {"var": c["var"], "si": f"{n}: media M1 codificada {le} {u:.0f}",
                    "no": f"{n}: media M1 codificada {gt} {u:.0f}"}
        cat = self.etiqueta_valor(c["var"], c["cat"]) if c["cat"] is not None else "poco frecuente"
        # one-hot: la columna vale 0 o 1, así que x ≤ 0.5 significa "no es esta categoría"
        if 0 < umbral < 1:
            return {"var": c["var"], "si": f"{n} ≠ {cat}", "no": f"{n} = {cat}"}
        return {"var": c["var"], "si": f"[{n} = {cat}] {le} {umbral:.3g}", "no": f"[{n} = {cat}] {gt} {umbral:.3g}"}

    # ------------------------------------------------------------- agregación
    def por_variable(self, aportes_col: np.ndarray, valores: dict | None = None) -> list[dict]:
        """Suma aportes por variable original y los ordena por magnitud."""
        acum: dict[str, float] = {}
        for i, a in enumerate(aportes_col):
            v = self.columnas[i]["var"]
            acum[v] = acum.get(v, 0.0) + float(a)
        filas = [{"var": v, "etq": self.nombre_var(v), "aporte": a,
                  **({"valor": self.valor_legible(v, valores[v])} if valores else {})} for v, a in acum.items()]
        return sorted(filas, key=lambda f: -abs(f["aporte"]))

    def correlaciones_legibles(self, corr_cols, top: int = 3) -> list[dict]:
        """[[col, r], ...] -> las `top` variables distintas con mayor |r| (etiqueta de su mejor columna)."""
        vistos, res = set(), []
        for j, r in corr_cols:
            v = self.columnas[j]["var"]
            if v in vistos:
                continue
            vistos.add(v)
            res.append({"etq": self.columnas[j]["etq"].replace(" (media M1 codificada)", ""), "r": r})
            if len(res) == top:
                break
        return res
