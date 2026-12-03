"""Outils d'exploration (LECTURE SEULE) pour la base auto RC `pricing_train.parquet`.

Inspiré de l'EDA du projet IAA pricing (`iaa-pricing/src/pricing/eda.py`) : on décrit, on mesure, on compare,
sans jamais modifier la table.

Adaptations à cette base :
- pas de base de test : la comparaison de distribution se fait **2003 vs 2004** ;
- `Exposure` vaut 1 et chaque police-année apparaît en 3 versions (a/b/c). Les sommes (exposition, nombre de
  sinistres, charge) sont divisées par le nombre de versions : elles s'expriment en **polices-années**. Les ratios
  (fréquence, coût moyen, prime pure) sont la moyenne des trois versions ;
- deux charges : brute (`charge_RC`) et écrêtée à 50 000 (`charge_RC_ecretee`).

Toutes les fonctions `plot_*` renvoient une figure plotly (à afficher avec `.show()` ou en fin de cellule).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

# ============================================================================= thème (repris du projet IAA)
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, TEXT, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
YEAR_COLOR = {2003: PALETTE[0], 2004: PALETTE[1]}

NB, CHARGE, CHARGE_EC, EXPO = "nb_sinistres_RC", "charge_RC", "charge_RC_ecretee", "Exposure"
TARGETS = [NB, CHARGE, CHARGE_EC]
MISSING = "(manquant)"


def setup(renderer: str | None = None) -> None:
    """Thème plotly par défaut. renderer : 'notebook', 'vscode', 'browser'…"""
    axis = dict(gridcolor=GRID, linecolor=GRID, zeroline=False, tickcolor=GRID,
                tickfont=dict(color=MUTED), title=dict(font=dict(color=MUTED)))
    pio.templates["pricing"] = go.layout.Template(layout=dict(
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=12, color=TEXT),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, colorway=PALETTE,
        title=dict(font=dict(size=15, color=TEXT), x=0.01, xanchor="left"),
        xaxis=axis, yaxis=axis,
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor="white", font=dict(color=TEXT), bordercolor=GRID),
        margin=dict(l=60, r=20, t=60, b=50), hovermode="closest",
    ))
    pio.templates.default = "pricing"
    if renderer:
        pio.renderers.default = renderer


def _line_kw(color: str) -> dict:
    """Style commun des courbes : trait de 2 px et marqueurs de 8 px de la même couleur."""
    return dict(mode="lines+markers", line=dict(width=2, color=color), marker=dict(size=8, color=color))


def _n_versions(d: pd.DataFrame) -> int:
    """Nombre de versions (a, b, c) dans la table ; 1 si la colonne `version` est absente.

    Sert à exprimer les sommes en polices-années (chaque police-année apparaît une fois par version).
    """
    return int(d["version"].nunique()) if "version" in d else 1


def is_numeric(s: pd.Series) -> bool:
    """Vrai pour une colonne numérique, hors booléens (traités comme des modalités)."""
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _sort_key(v):
    """Tri : nombres / intervalles d'abord (par valeur), puis texte, « (manquant) » en dernier."""
    s = str(v)
    if s == MISSING:
        return (2, 0.0, s)
    # intervalle « (a, b] », tranche « 51-60 » ou « >100 », nombre : on trie sur la première borne
    m = re.match(r"^[\(\[]?\s*(>)?(-?\d+(?:\.\d+)?)", s)
    if m:
        return (0, float(m.group(2)) + (0.5 if m.group(1) else 0), "")
    m = re.match(r"(\D*)(\d+(?:\.\d+)?)", s)   # tri naturel : P2 < P10, A2 < A10, « P2-P7 » < P8
    return (1, float(m.group(2)), m.group(1)) if m else (1, np.inf, s)


def ordre_modalites(index, d: pd.DataFrame | None = None, col: str | None = None) -> list:
    """Ordre d'affichage des modalités.

    Ordre propre d'une catégorie ordonnée ; sinon tri numérique (naturel : P2 < P10), puis alphabétique.
    """
    if d is not None and col is not None and isinstance(d[col].dtype, pd.CategoricalDtype) and d[col].cat.ordered:
        cats = [str(c) for c in d[col].cat.categories]
        return [c for c in cats if c in set(index)] + [i for i in index if i not in cats]
    return sorted(index, key=_sort_key)


def bins(d: pd.DataFrame, col: str, n_bins: int = 10, max_levels: int = 20) -> pd.Series:
    """Variable en modalités (texte), « (manquant) » pour les valeurs absentes.

    Une numérique avec plus de `max_levels` valeurs distinctes est découpée en `n_bins` quantiles.
    """
    x = d[col]
    if is_numeric(x) and x.nunique() > max_levels:
        edges = np.unique(np.quantile(x.dropna(), np.linspace(0, 1, n_bins + 1)))
        x = pd.cut(x, edges, include_lowest=True, duplicates="drop")
    elif is_numeric(x):
        x = x.map(lambda v: f"{v:g}" if pd.notna(v) else v)
    return x.astype("object").where(x.notna(), MISSING).astype(str)


# ============================================================================= tableaux
def kpis(d: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """Exposition (polices-années), sinistres, fréquence, coût moyen, prime pure brute et écrêtée."""
    k = _n_versions(d)
    g = d.groupby(by, observed=True)
    t = pd.DataFrame({
        "lignes": g.size(),
        "exposition": g[EXPO].sum() / k,
        "nb_sinistres": g[NB].sum() / k,
        "charge": g[CHARGE].sum() / k,
        "charge_ecretee": g[CHARGE_EC].sum() / k,
    })
    t["part_expo"] = t.exposition / t.exposition.sum()
    t["fréquence"] = t.nb_sinistres / t.exposition
    t["coût_moyen"] = t.charge / t.nb_sinistres.replace(0, np.nan)
    t["coût_moyen_ecrete"] = t.charge_ecretee / t.nb_sinistres.replace(0, np.nan)
    t["prime_pure"] = t.charge / t.exposition
    t["prime_pure_ecretee"] = t.charge_ecretee / t.exposition
    return t


def portfolio(d: pd.DataFrame) -> pd.Series:
    """Indicateurs du portefeuille entier."""
    return kpis(d.assign(_all="portefeuille"), "_all").iloc[0]


def one_way(d: pd.DataFrame, col: str, n_bins: int = 10) -> pd.DataFrame:
    """Analyse univariée actuarielle d'une variable (modalités ordonnées)."""
    t = kpis(d.assign(_x=bins(d, col, n_bins)), "_x")
    t = t.loc[ordre_modalites(list(t.index), d, col)]
    t.index.name = col
    return t


def quality_table(d: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Une ligne par variable : type, modalités, % manquant, min / médiane / max, modalité dominante."""
    rows = []
    for c in cols:
        s = d[c]
        num = is_numeric(s)
        vc = s.astype(str).value_counts(normalize=True)
        rows.append({
            "variable": c, "type": str(s.dtype), "modalités": s.nunique(),
            "% manquant": round(100 * s.isna().mean(), 2),
            "min": s.min() if num else None, "médiane": s.median() if num else None, "max": s.max() if num else None,
            "modalité dominante": vc.index[0], "part dominante (%)": round(100 * vc.iloc[0], 1),
        })
    return pd.DataFrame(rows).set_index("variable")


def numeric_summary(d: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Statistiques descriptives des variables numériques, avec asymétrie et valeurs extrêmes (règle 1,5 × IQR)."""
    t = d[cols].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T
    t["asymétrie"] = d[cols].skew()
    q1, q3 = d[cols].quantile(0.25), d[cols].quantile(0.75)
    iqr = q3 - q1
    t["% hors 1,5×IQR"] = ((d[cols] < q1 - 1.5 * iqr) | (d[cols] > q3 + 1.5 * iqr)).mean() * 100
    return t.round(3)


def categorical_summary(d: pd.DataFrame, cols: list[str], rare: float = 0.01) -> pd.DataFrame:
    """Une ligne par variable catégorielle : modalités, modalités rares et écart de fréquence.

    Une modalité est rare si elle pèse moins de `rare` de l'exposition.
    """
    rows = []
    for c in cols:
        t = one_way(d, c)
        ok = t[t.part_expo >= rare]
        rows.append({
            "variable": c, "modalités": len(t), f"modalités < {rare:.0%}": int((t.part_expo < rare).sum()),
            "part de la plus grande": round(t.part_expo.max(), 3),
            "fréquence min": ok["fréquence"].min(), "fréquence max": ok["fréquence"].max(),
            "ratio fréquence max/min": ok["fréquence"].max() / ok["fréquence"].min(),
        })
    return pd.DataFrame(rows).set_index("variable").round(4)


# ============================================================================= liens entre variables
def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """V de Cramér corrigé du biais (Bergsma 2013) entre deux variables qualitatives."""
    ct = pd.crosstab(x, y).to_numpy().astype(float)
    n = ct.sum()
    if n == 0 or min(ct.shape) < 2:
        return np.nan
    exp = ct.sum(1, keepdims=True) @ ct.sum(0, keepdims=True) / n
    chi2 = ((ct - exp) ** 2 / exp).sum()
    r, k = ct.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    den = min(kc - 1, rc - 1)
    return float(np.sqrt(phi2 / den)) if den > 0 else np.nan


def cramers_matrix(d: pd.DataFrame, cols: list[str], n_bins: int = 10) -> pd.DataFrame:
    """Matrice des V de Cramér ; les numériques sont découpées en quantiles."""
    B = {c: bins(d, c, n_bins) for c in cols}
    m = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            m.loc[a, b] = m.loc[b, a] = cramers_v(B[a], B[b])
    return m


def top_pairs(m: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Les `n` couples les plus liés d'une matrice symétrique (corrélation ou V de Cramér)."""
    iu = np.triu_indices(len(m), 1)
    t = pd.DataFrame({"variable 1": m.index[iu[0]], "variable 2": m.columns[iu[1]], "valeur": m.to_numpy()[iu]})
    return t.reindex(t.valeur.abs().sort_values(ascending=False).index).head(n).reset_index(drop=True)


def psi(a: pd.Series, b: pd.Series) -> float:
    """Population Stability Index entre deux distributions de modalités (texte)."""
    pa, pb = a.value_counts(normalize=True), b.value_counts(normalize=True)
    idx = pa.index.union(pb.index)
    pa, pb = pa.reindex(idx, fill_value=0).clip(lower=1e-4), pb.reindex(idx, fill_value=0).clip(lower=1e-4)
    return float(((pa - pb) * np.log(pa / pb)).sum())


def drift_table(d: pd.DataFrame, cols: list[str], n_bins: int = 10) -> pd.DataFrame:
    """PSI 2004 vs 2003 par variable : < 0,1 stable ; 0,1-0,25 à surveiller ; > 0,25 dérive."""
    rows = []
    for c in cols:
        x = bins(d, c, n_bins)
        p = psi(x[d.Year == 2003], x[d.Year == 2004])
        rows.append({"variable": c, "PSI 2004 vs 2003": round(p, 4),
                     "lecture": "stable" if p < 0.1 else ("à surveiller" if p < 0.25 else "dérive")})
    return pd.DataFrame(rows).set_index("variable").sort_values("PSI 2004 vs 2003", ascending=False)


def variable_ranking(d: pd.DataFrame, cols: list[str], n_bins: int = 10, min_expo: float = 0.01) -> pd.DataFrame:
    """Synthèse par variable : écart de fréquence et de prime pure entre modalités (≥ `min_expo` de l'exposition),
    écart pondéré à la moyenne (pouvoir discriminant brut, sans tenir compte des corrélations) et PSI."""
    tot = portfolio(d)
    rows = []
    for c in cols:
        t = one_way(d, c, n_bins)
        ok = t[t.part_expo >= min_expo]
        rows.append({
            "variable": c, "groupe": "numérique" if is_numeric(d[c]) else "catégorielle", "modalités": len(t),
            "ratio fréquence max/min": ok["fréquence"].max() / ok["fréquence"].min(),
            "ratio prime pure max/min": ok["prime_pure_ecretee"].max() / max(ok["prime_pure_ecretee"].min(), 1e-9),
            "écart moyen fréquence (%)": 100 * (t.part_expo * (t["fréquence"] / tot["fréquence"] - 1).abs()).sum(),
            "PSI 2004 vs 2003": psi(bins(d, c, n_bins)[d.Year == 2003], bins(d, c, n_bins)[d.Year == 2004]),
        })
    return pd.DataFrame(rows).set_index("variable").sort_values("écart moyen fréquence (%)", ascending=False).round(3)


# ============================================================================= graphiques : cibles
def hist(values, title: str, log: bool = False, n_bins: int = 60, color: str = PALETTE[0], vline: float | None = None):
    """Histogramme PRÉ-AGRÉGÉ (numpy) : le notebook ne stocke que les barres."""
    v = pd.Series(values).dropna().astype(float).to_numpy()
    if log:
        v = np.log10(np.clip(v, 1, None))
    h, e = np.histogram(v, bins=n_bins)
    fig = go.Figure(go.Bar(x=(e[:-1] + e[1:]) / 2, y=h, width=np.diff(e),
                           marker=dict(color=color, line=dict(color=SURFACE, width=1)),
                           hovertemplate="%{x:.3g}<br>%{y:,} lignes<extra></extra>"))
    if vline is not None:
        fig.add_vline(x=np.log10(vline) if log else vline, line=dict(dash="dash", color=MUTED))
    fig.update_layout(title=title, height=340, bargap=0)
    fig.update_yaxes(title_text="lignes")
    if log:
        fig.update_xaxes(title_text="log10(montant)")
    return fig


def plot_targets(d: pd.DataFrame, cap: float = 50_000):
    """Cibles : répartition du nombre de sinistres, distribution de la charge (log), KPI par année."""
    k = _n_versions(d)
    nb = d[NB].value_counts().sort_index() / k
    pos = d.loc[d[NB] > 0]
    sev = (pos[CHARGE] / pos[NB])[lambda s: s > 0]
    ky = kpis(d, "Year")
    fig = make_subplots(rows=2, cols=2, vertical_spacing=0.18, horizontal_spacing=0.1,
                        subplot_titles=("nombre de sinistres (polices-années, log)",
                                        "coût par sinistre (log10)",
                                        "fréquence par année", "prime pure par année"))
    fig.add_trace(go.Bar(x=[f"{i:g}" for i in nb.index], y=nb, marker=dict(color=PALETTE[0]), showlegend=False,
                         hovertemplate="%{x} sinistre(s)<br>%{y:,.0f} polices-années<extra></extra>"), row=1, col=1)
    lv = np.log10(sev.to_numpy())
    h, e = np.histogram(lv, bins=50)
    fig.add_trace(go.Bar(x=(e[:-1] + e[1:]) / 2, y=h, width=np.diff(e), marker=dict(color=PALETTE[1]), showlegend=False,
                         customdata=10 ** ((e[:-1] + e[1:]) / 2),
                         hovertemplate="≈ %{customdata:,.0f}<br>%{y:,} lignes<extra></extra>"), row=1, col=2)
    fig.add_vline(x=np.log10(cap), line=dict(dash="dash", color=MUTED), row=1, col=2)
    yrs = [str(int(y)) for y in ky.index]
    fig.add_trace(go.Scatter(x=yrs, y=ky["fréquence"], showlegend=False, **_line_kw(PALETTE[0]),
                             hovertemplate="%{x}<br>fréquence %{y:.4f}<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(x=yrs, y=ky.prime_pure, name="brute", **_line_kw(PALETTE[1]),
                             hovertemplate="%{x}<br>brute %{y:,.1f}<extra></extra>"), row=2, col=2)
    fig.add_trace(go.Scatter(x=yrs, y=ky.prime_pure_ecretee, name="écrêtée", **_line_kw(PALETTE[2]),
                             hovertemplate="%{x}<br>écrêtée %{y:,.1f}<extra></extra>"), row=2, col=2)
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_yaxes(rangemode="tozero", row=2)
    fig.update_xaxes(type="category", row=2)
    fig.update_layout(title="Cibles : nombre et coût des sinistres RC (trait : écrêtement)", height=660,
                      legend=dict(orientation="h", y=-0.1, x=1, xanchor="right", title_text="prime pure"))
    return fig


def frequent_amounts(d: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Coûts par sinistre qui reviennent le plus souvent (lignes à 1 sinistre), par année.

    Un même montant répété des centaines de fois signale un forfait (barème), pas un coût réel observé.
    """
    one = d.loc[d[NB] == 1]
    t = pd.crosstab(one[CHARGE], one.Year) / _n_versions(d)
    t.columns = [str(int(c)) for c in t.columns]
    t["total"] = t.sum(axis=1)
    t["part des sinistres (%)"] = 100 * t.total / t.total.sum()
    t.index.name = "coût du sinistre"
    return t.sort_values("total", ascending=False).head(n).round(1)


def mean_excess(x, n_points: int = 60) -> pd.DataFrame:
    """Fonction d'excès moyen e(u) = E[X − u | X > u] : croissante et linéaire ⇒ queue lourde (Pareto)."""
    x = np.sort(np.asarray(x, float))
    us = np.quantile(x, np.linspace(0.5, 0.995, n_points))
    lignes = [{"seuil": u, "excès_moyen": (x[x > u] - u).mean(), "n_au_dessus": int((x > u).sum())} for u in us]
    return pd.DataFrame(lignes)


def plot_mean_excess(d: pd.DataFrame, cap: float = 50_000):
    """Courbe d'excès moyen du coût par sinistre (lignes sinistrées), avec le seuil d'écrêtement en pointillés."""
    pos = d.loc[d[NB] > 0]
    me = mean_excess((pos[CHARGE] / pos[NB])[lambda s: s > 0])
    fig = go.Figure(go.Scatter(x=me.seuil, y=me.excès_moyen, customdata=me.n_au_dessus, **_line_kw(PALETTE[1]),
                               hovertemplate="seuil %{x:,.0f}<br>excès moyen %{y:,.0f}"
                                             "<br>%{customdata} au-dessus<extra></extra>"))
    fig.add_vline(x=cap, line=dict(dash="dash", color=MUTED))
    fig.update_layout(title="Excès moyen du coût par sinistre (pente croissante ⇒ queue lourde)", height=360)
    fig.update_xaxes(type="log", title_text="seuil u (log)")
    fig.update_yaxes(title_text="E[X − u | X > u]")
    return fig


# ============================================================================= graphiques : fiche variable
def plot_variable(d: pd.DataFrame, col: str, n_bins: int = 10, title: str | None = None):
    """Fiche variable : part de l'exposition 2003 vs 2004, fréquence, coût moyen, prime pure (brute et écrêtée).

    4 panneaux alignés, un axe y chacun. Pointillés = moyenne du portefeuille.
    """
    dd = d.assign(_x=bins(d, col, n_bins))
    k = kpis(dd, "_x")
    idx = ordre_modalites(list(k.index), d, col)
    k = k.loc[idx]
    shares = {y: kpis(dd[dd.Year == y], "_x").part_expo.reindex(idx).fillna(0) for y in sorted(d.Year.unique())}
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.22, 0.26, 0.26, 0.26],
                        subplot_titles=("part de l'exposition (2003 vs 2004)", "fréquence (sinistres / police-année)",
                                        "coût moyen (charge / sinistre)", "prime pure (charge / police-année)"))
    for y, s in shares.items():
        fig.add_trace(go.Bar(x=idx, y=s, name=str(int(y)), opacity=0.8,
                             marker=dict(color=YEAR_COLOR.get(int(y), MUTED)),
                             hovertemplate=f"{int(y)}<br>%{{x}} : %{{y:.1%}}<extra></extra>"), row=1, col=1)
    cd = np.stack([k.exposition, k.nb_sinistres], axis=-1)
    hov = "<br>exposition %{customdata[0]:,.0f}<br>sinistres %{customdata[1]:,.0f}<extra></extra>"
    fig.add_trace(go.Scatter(x=idx, y=k["fréquence"], showlegend=False, customdata=cd, **_line_kw(PALETTE[2]),
                             hovertemplate="%{x}<br>fréquence %{y:.4f}" + hov), row=2, col=1)
    series = (("coût_moyen", "brut", PALETTE[6], 3), ("coût_moyen_ecrete", "écrêté", PALETTE[3], 3),
              ("prime_pure", "brute", PALETTE[6], 4), ("prime_pure_ecretee", "écrêtée", PALETTE[3], 4))
    for c, name, color, r in series:
        fig.add_trace(go.Scatter(x=idx, y=k[c], name=name, legendgroup=name.rstrip("e"), showlegend=(r == 3),
                                 customdata=cd, **_line_kw(color),
                                 hovertemplate="%{x}<br>" + c + " %{y:,.1f}" + hov), row=r, col=1)
    tot = portfolio(d)
    for r, c in ((2, "fréquence"), (3, "coût_moyen_ecrete"), (4, "prime_pure_ecretee")):
        fig.add_hline(y=tot[c], line=dict(color=MUTED, dash="dot", width=1), row=r, col=1)
    fig.update_yaxes(tickformat=".0%", row=1, col=1)
    fig.update_yaxes(rangemode="tozero")
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=idx)
    fig.update_layout(title=title or f"Fiche variable — {col}", height=780, barmode="group",
                      legend=dict(orientation="h", y=1.07, x=1, xanchor="right"))
    return fig


# ============================================================================= graphiques : groupe numérique
def plot_numeric_distributions(d: pd.DataFrame, cols: list[str], n_cols: int = 2, n_bins: int = 40):
    """Une facette par variable numérique : histogramme pré-agrégé, 2003 et 2004 superposés (en part)."""
    n_rows = int(np.ceil(len(cols) / n_cols))
    fig = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=cols, vertical_spacing=0.14, horizontal_spacing=0.08)
    for i, c in enumerate(cols):
        r, cc = i // n_cols + 1, i % n_cols + 1
        x = d[c].dropna().astype(float)
        discrete = x.nunique() <= 12
        for y in sorted(d.Year.unique()):
            v = d.loc[d.Year == y, c].dropna().astype(float)
            if discrete:
                p = v.value_counts(normalize=True).sort_index()
                xs, ys, w = p.index.to_numpy(), p.to_numpy(), 0.4
                xs = xs + (-0.2 if y == 2003 else 0.2)
            else:
                e = np.histogram_bin_edges(x, bins=n_bins)
                h, _ = np.histogram(v, bins=e)
                xs, ys, w = (e[:-1] + e[1:]) / 2, h / h.sum(), np.diff(e)
            fig.add_trace(go.Bar(x=xs, y=ys, width=w, name=str(int(y)), legendgroup=str(int(y)), showlegend=(i == 0),
                                 marker=dict(color=YEAR_COLOR.get(int(y), MUTED)), opacity=0.6,
                                 hovertemplate=f"{c} ({int(y)})<br>%{{x:.3g}} : %{{y:.2%}}<extra></extra>"),
                          row=r, col=cc)
        fig.update_yaxes(tickformat=".0%", row=r, col=cc)
    fig.update_layout(title="Distributions des variables numériques (part des lignes, 2003 vs 2004)",
                      barmode="overlay", bargap=0, height=300 * n_rows + 120,
                      legend=dict(orientation="h", y=-0.08, x=1, xanchor="right"))
    return fig


def plot_boxes(d: pd.DataFrame, cols: list[str]):
    """Boîtes à moustaches pré-calculées (quartiles, moustaches 1,5 × IQR), une facette par variable.

    Les valeurs extrêmes restent visibles sans stocker les 140 000 points dans le notebook.
    """
    fig = make_subplots(rows=1, cols=len(cols), subplot_titles=cols, horizontal_spacing=0.06)
    for i, c in enumerate(cols, start=1):
        x = d[c].dropna().astype(float)
        q1, med, q3 = x.quantile([0.25, 0.5, 0.75])
        lo, hi = x[x >= q1 - 1.5 * (q3 - q1)].min(), x[x <= q3 + 1.5 * (q3 - q1)].max()
        out = x[(x < lo) | (x > hi)].value_counts()
        fig.add_trace(go.Box(q1=[q1], median=[med], q3=[q3], lowerfence=[lo], upperfence=[hi], mean=[x.mean()],
                             x=[c], name=c, marker=dict(color=PALETTE[i % len(PALETTE)]), showlegend=False,
                             boxpoints=False), row=1, col=i)
        if len(out):
            fig.add_trace(go.Scatter(x=[c] * len(out), y=out.index, mode="markers", showlegend=False,
                                     marker=dict(size=np.clip(4 + np.log1p(out.to_numpy()) * 2, 5, 14),
                                                 color=PALETTE[i % len(PALETTE)], opacity=0.6),
                                     customdata=out.to_numpy(),
                                     hovertemplate=f"{c} = %{{y:g}}<br>%{{customdata}} lignes<extra></extra>"),
                          row=1, col=i)
    fig.update_layout(title="Boîtes à moustaches (points = valeurs au-delà de 1,5 × IQR, taille ∝ effectif)",
                      height=420)
    return fig


def plot_corr(m: pd.DataFrame, title: str, zmin: float = -1, colorscale: str = "RdBu"):
    """Carte de chaleur d'une matrice symétrique (corrélation ou V de Cramér), triangle inférieur."""
    z = m.to_numpy().copy()
    z[np.triu_indices(len(m), 1)] = np.nan
    fig = go.Figure(go.Heatmap(z=z, x=list(m.columns), y=list(m.index), zmin=zmin, zmax=1, colorscale=colorscale,
                               reversescale=(colorscale == "RdBu"),
                               text=np.where(np.isnan(z), "", np.round(z, 2).astype(str)), texttemplate="%{text}",
                               hovertemplate="%{y} × %{x}<br>%{z:.3f}<extra></extra>"))
    fig.update_layout(title=title, height=max(380, 34 * len(m) + 160), width=max(520, 40 * len(m) + 260))
    fig.update_yaxes(autorange="reversed")
    return fig


def plot_numeric_vs_targets(d: pd.DataFrame, cols: list[str], n_bins: int = 10, n_cols: int = 2):
    """Une facette par variable numérique : fréquence par tranche (axe gauche) — vue groupée des effets."""
    n_rows = int(np.ceil(len(cols) / n_cols))
    fig = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=cols, vertical_spacing=0.16, horizontal_spacing=0.08)
    tot = portfolio(d)
    for i, c in enumerate(cols):
        r, cc = i // n_cols + 1, i % n_cols + 1
        t = one_way(d, c, n_bins)
        fig.add_trace(go.Scatter(x=list(t.index), y=t["fréquence"], showlegend=False, customdata=t.exposition,
                                 **_line_kw(PALETTE[2]),
                                 hovertemplate=f"{c} %{{x}}<br>fréquence %{{y:.4f}}"
                                               "<br>exposition %{customdata:,.0f}<extra></extra>"),
                      row=r, col=cc)
        fig.add_hline(y=tot["fréquence"], line=dict(color=MUTED, dash="dot", width=1), row=r, col=cc)
        fig.update_xaxes(type="category", row=r, col=cc)
    fig.update_yaxes(rangemode="tozero")
    fig.update_layout(title="Fréquence par tranche — variables numériques (pointillés = moyenne)",
                      height=300 * n_rows + 80)
    return fig


# ============================================================================= graphiques : groupe catégoriel
def plot_categorical_shares(d: pd.DataFrame, cols: list[str], n_cols: int = 3, rare: float = 0.01):
    """Une facette par variable catégorielle : part de l'exposition par modalité ; modalités rares en rouge."""
    n_rows = int(np.ceil(len(cols) / n_cols))
    fig = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=cols, vertical_spacing=0.12, horizontal_spacing=0.06)
    for i, c in enumerate(cols):
        r, cc = i // n_cols + 1, i % n_cols + 1
        t = one_way(d, c)
        colors = [PALETTE[7] if p < rare else PALETTE[0] for p in t.part_expo]
        fig.add_trace(go.Bar(x=list(t.index), y=t.part_expo, marker=dict(color=colors), showlegend=False,
                             customdata=t.exposition,
                             hovertemplate=f"{c} = %{{x}}<br>%{{y:.1%}} de l'exposition"
                                           "<br>%{customdata:,.0f} polices-années<extra></extra>"),
                      row=r, col=cc)
        fig.update_xaxes(type="category", tickangle=-35, row=r, col=cc)
        fig.update_yaxes(tickformat=".0%", row=r, col=cc)
    fig.update_layout(title=f"Répartition des variables catégorielles "
                            f"(rouge : modalité < {rare:.0%} de l'exposition)",
                      height=330 * n_rows + 80)
    return fig


def plot_categorical_vs_targets(d: pd.DataFrame, cols: list[str], n_cols: int = 3):
    """Une facette par variable catégorielle : fréquence par modalité, barres d'erreur ± 2σ (Poisson)."""
    n_rows = int(np.ceil(len(cols) / n_cols))
    fig = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=cols, vertical_spacing=0.12, horizontal_spacing=0.06)
    tot = portfolio(d)
    for i, c in enumerate(cols):
        r, cc = i // n_cols + 1, i % n_cols + 1
        t = one_way(d, c)
        err = 2 * np.sqrt(t.nb_sinistres) / t.exposition
        fig.add_trace(go.Scatter(x=list(t.index), y=t["fréquence"], mode="markers", showlegend=False,
                                 marker=dict(size=9, color=PALETTE[2]),
                                 error_y=dict(array=err, color=MUTED, thickness=1),
                                 customdata=t.exposition,
                                 hovertemplate=f"{c} = %{{x}}<br>fréquence %{{y:.4f}}"
                                               "<br>exposition %{customdata:,.0f}<extra></extra>"),
                      row=r, col=cc)
        fig.add_hline(y=tot["fréquence"], line=dict(color=MUTED, dash="dot", width=1), row=r, col=cc)
        fig.update_xaxes(type="category", tickangle=-35, row=r, col=cc)
    fig.update_yaxes(rangemode="tozero")
    fig.update_layout(title="Fréquence par modalité ± 2 écarts-types (pointillés = moyenne du portefeuille)",
                      height=330 * n_rows + 80)
    return fig


# ============================================================================= graphiques : synthèse et interactions
def plot_ranking(t: pd.DataFrame, col: str = "écart moyen fréquence (%)"):
    """Barres horizontales : pouvoir discriminant brut de chaque variable, coloré par groupe."""
    t = t.sort_values(col)
    colors = [PALETTE[0] if g == "numérique" else PALETTE[1] for g in t.groupe]
    fig = go.Figure(go.Bar(y=list(t.index), x=t[col], orientation="h", marker=dict(color=colors),
                           customdata=np.stack([t.groupe, t["ratio fréquence max/min"]], axis=-1),
                           hovertemplate="%{y} (%{customdata[0]})<br>%{x:.2f} %"
                                         "<br>max/min %{customdata[1]:.2f}<extra></extra>"))
    fig.update_layout(title=f"Pouvoir discriminant brut — {col} (bleu : numérique, orange : catégorielle)",
                      height=26 * len(t) + 160, margin=dict(l=170))
    return fig


def plot_drift(t: pd.DataFrame):
    """Barres du PSI 2004 vs 2003 (table de `drift_table`) : vert < 0,1 ; orange 0,1 à 0,25 ; rouge > 0,25."""
    t = t.sort_values("PSI 2004 vs 2003")
    colors = [PALETTE[2] if p < 0.1 else (PALETTE[3] if p < 0.25 else PALETTE[7]) for p in t["PSI 2004 vs 2003"]]
    fig = go.Figure(go.Bar(y=list(t.index), x=t["PSI 2004 vs 2003"], orientation="h", marker=dict(color=colors),
                           hovertemplate="%{y}<br>PSI %{x:.4f}<extra></extra>"))
    for v in (0.1, 0.25):
        fig.add_vline(x=v, line=dict(dash="dot", color=MUTED))
    fig.update_layout(title="Stabilité 2004 vs 2003 (PSI ; seuils 0,1 et 0,25)", height=26 * len(t) + 160,
                      margin=dict(l=170))
    return fig


def plot_interaction(d: pd.DataFrame, a: str, b: str, value: str = "fréquence", n_bins: int = 6,
                     min_expo: float = 100):
    """Carte croisée a × b : `value` par cellule (cellules de moins de `min_expo` polices-années masquées)."""
    dd = d.assign(_a=bins(d, a, n_bins), _b=bins(d, b, n_bins))
    t = kpis(dd, ["_a", "_b"])
    z = t[value].where(t.exposition >= min_expo).unstack("_b")
    e = t.exposition.unstack("_b").reindex_like(z)
    z = z.loc[ordre_modalites(list(z.index), d, a), ordre_modalites(list(z.columns), d, b)]
    e = e.loc[z.index, z.columns]
    fmt = ".3f" if value == "fréquence" else ",.0f"
    fig = go.Figure(go.Heatmap(z=z.to_numpy(), x=list(z.columns), y=list(z.index), colorscale="Blues",
                               customdata=e.to_numpy(), texttemplate="%{z:" + fmt + "}",
                               hovertemplate=f"{a} %{{y}} × {b} %{{x}}<br>{value} %{{z:{fmt}}}"
                                             "<br>exposition %{customdata:,.0f}<extra></extra>"))
    fig.update_xaxes(type="category", title_text=b)
    fig.update_yaxes(type="category", title_text=a)
    fig.update_layout(title=f"Interaction {a} × {b} — {value} (cases vides : moins de {min_expo:g} polices-années)",
                      height=max(380, 40 * len(z) + 180), margin=dict(l=150))
    return fig


def plot_crosstab(d: pd.DataFrame, a: str, b: str):
    """Croisement a × b : part de l'exposition (gauche) et fréquence (droite) par case.

    Une case vide est une combinaison jamais observée.
    """
    k = kpis(d, [a, b])
    ra = ordre_modalites([str(x) for x in d[a].dropna().unique()], d, a)
    rb = ordre_modalites([str(x) for x in d[b].dropna().unique()], d, b)
    k.index = k.index.set_levels([lvl.astype(str) for lvl in k.index.levels])
    share = k.part_expo.unstack(b).reindex(index=ra, columns=rb)
    freq = k["fréquence"].unstack(b).reindex(index=ra, columns=rb)
    expo = k.exposition.unstack(b).reindex(index=ra, columns=rb)
    fig = make_subplots(rows=1, cols=2, subplot_titles=("part de l'exposition", "fréquence"), horizontal_spacing=0.06)
    fig.add_trace(go.Heatmap(z=share.to_numpy(), x=rb, y=ra, colorscale="Blues", showscale=False,
                             texttemplate="%{z:.1%}",
                             customdata=expo.to_numpy(),
                             hovertemplate=f"{a} %{{y}}<br>{b} %{{x}}<br>%{{z:.1%}} de l'exposition"
                                           "<br>%{customdata:,.0f} polices-années<extra></extra>"),
                  row=1, col=1)
    fig.add_trace(go.Heatmap(z=freq.to_numpy(), x=rb, y=ra, colorscale="Greens", showscale=False,
                             texttemplate="%{z:.4f}",
                             customdata=expo.to_numpy(),
                             hovertemplate=f"{a} %{{y}}<br>{b} %{{x}}<br>fréquence %{{z:.4f}}"
                                           "<br>%{customdata:,.0f} polices-années<extra></extra>"),
                  row=1, col=2)
    fig.update_xaxes(type="category", title_text=b)
    fig.update_yaxes(type="category", autorange="reversed")
    fig.update_yaxes(showticklabels=False, row=1, col=2)   # mêmes lignes que le panneau de gauche
    fig.update_layout(title=f"Croisement {a} × {b} (case vide : combinaison jamais observée)",
                      height=max(380, 60 * len(ra) + 180), margin=dict(l=190))
    return fig


def plot_versions(d: pd.DataFrame):
    """Indicateurs par version a / b / c : vérifie que les trois réalisations racontent la même chose."""
    t = kpis(d, "version")
    fig = make_subplots(rows=1, cols=3, subplot_titles=("fréquence", "coût moyen", "prime pure"))
    x = list(t.index)
    fig.add_trace(go.Bar(x=x, y=t["fréquence"], marker=dict(color=PALETTE[2]), showlegend=False,
                         hovertemplate="version %{x}<br>%{y:.4f}<extra></extra>"), row=1, col=1)
    for j, (a, b) in enumerate((("coût_moyen", "coût_moyen_ecrete"), ("prime_pure", "prime_pure_ecretee")), start=2):
        fig.add_trace(go.Bar(x=x, y=t[a], name="brut", marker=dict(color=PALETTE[6]),
                             showlegend=(j == 2), legendgroup="brut",
                             hovertemplate="version %{x}<br>brut %{y:,.1f}<extra></extra>"), row=1, col=j)
        fig.add_trace(go.Bar(x=x, y=t[b], name="écrêté", marker=dict(color=PALETTE[3]),
                             showlegend=(j == 2), legendgroup="ecrete",
                             hovertemplate="version %{x}<br>écrêté %{y:,.1f}<extra></extra>"), row=1, col=j)
    fig.update_xaxes(type="category")
    fig.update_layout(title="Indicateurs par version a / b / c", height=400, barmode="group",
                      legend=dict(orientation="h", y=-0.15, x=1, xanchor="right"))
    return fig


def plot_observe_predit(t: pd.DataFrame, title: str | None = None, label: str = "fréquence"):
    """Contrôle observé / prédit (table de `prep_rc.observe_vs_predit`).

    Haut : exposition. Milieu : observé et prédit par unité d'exposition. Bas : ratio O/P avec bande ±2σ.
    """
    x = [str(i) for i in t.index]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.2, 0.4, 0.4],
                        subplot_titles=("exposition (polices-années)", f"{label} observée et prédite",
                                        "observé / prédit (±2σ)"))
    fig.add_trace(go.Bar(x=x, y=t.exposition, marker=dict(color=GRID), showlegend=False,
                         hovertemplate="%{x}<br>%{y:,.0f} polices-années<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=t["observé / expo"], name="observé", **_line_kw(PALETTE[1]),
                             hovertemplate="%{x}<br>observé %{y:.4g}<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=t["prédit / expo"], name="prédit", **_line_kw(PALETTE[0]),
                             hovertemplate="%{x}<br>prédit %{y:.4g}<extra></extra>"), row=2, col=1)
    bande_haute, bande_basse = list(1 + t["±2σ"]), list((1 - t["±2σ"])[::-1])
    fig.add_trace(go.Scatter(x=x + x[::-1], y=bande_haute + bande_basse, fill="toself", mode="lines",
                             fillcolor="rgba(82,81,78,0.12)", line=dict(width=0), hoverinfo="skip", showlegend=False),
                  row=3, col=1)
    colors = [PALETTE[7] if h else PALETTE[2] for h in t["hors intervalle"]]
    fig.add_trace(go.Scatter(x=x, y=t["O/P"], mode="lines+markers", line=dict(width=2, color=PALETTE[2]),
                             marker=dict(size=9, color=colors), showlegend=False,
                             hovertemplate="%{x}<br>O/P %{y:.3f}<extra></extra>"), row=3, col=1)
    fig.add_hline(y=1, line=dict(color=MUTED, dash="dot", width=1), row=3, col=1)
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=x)
    fig.update_yaxes(rangemode="tozero", row=2, col=1)
    k = t.attrs.get("facteur_alignement", 1.0)
    titre = f"Observé / prédit — {t.index.name} (niveau aligné ×{k:.3f} ; rouge : hors ±2σ)"
    fig.update_layout(title=title or titre,
                      height=660, legend=dict(orientation="h", y=-0.08, x=1, xanchor="right"))
    return fig
