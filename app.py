import itertools
import numpy as np
import plotly.graph_objects as go
from scipy.optimize import linprog
import streamlit as st

st.set_page_config(page_title="Programmation Linéaire - Méthode Graphique", layout="wide")


def format_num(val):
    if abs(val - round(val)) < 1e-7:
        return str(int(round(val)))
    return f"{val:.4g}"


def format_expr_latex(c1, c2):
    terms = []
    if abs(c1) > 1e-9:
        if abs(c1 - 1) < 1e-9:
            terms.append("x_1")
        elif abs(c1 + 1) < 1e-9:
            terms.append("-x_1")
        else:
            terms.append(f"{format_num(c1)} x_1")
    if abs(c2) > 1e-9:
        sign = " + " if (c2 > 0 and terms) else (" - " if (c2 < 0 and terms) else ("-" if c2 < 0 else ""))
        val = abs(c2)
        coef_str = "" if abs(val - 1) < 1e-9 else f"{format_num(val)} "
        terms.append(f"{sign}{coef_str}x_2")
    return "".join(terms) if terms else "0"


def generate_primal_latex(sense, c1, c2, constraints, sign1, sign2):
    sense_str = "\\max" if sense == "Maximiser" else "\\min"
    obj_str = format_expr_latex(c1, c2)
    lines = [
        "\\begin{equation*}",
        "\\begin{aligned}",
        f"& {sense_str} && Z = {obj_str} \\\\",
        "& \\text{s.c.} &&"
    ]
    for i, (a1, a2, op, b) in enumerate(constraints):
        op_tex = "\\le" if op == "<=" else ("\\ge" if op == ">=" else "=")
        lhs = format_expr_latex(a1, a2)
        prefix = "" if i == 0 else "& && "
        lines.append(f"{prefix}{lhs} {op_tex} {format_num(b)} \\\\")

    def sign_tex(var_name, s):
        if s == ">= 0":
            return f"{var_name} \\ge 0"
        elif s == "<= 0":
            return f"{var_name} \\le 0"
        return f"{var_name} \\in \\mathbb{{R}}"

    lines.append(f"& && {sign_tex('x_1', sign1)}, \\quad {sign_tex('x_2', sign2)}")
    lines.append("\\end{aligned}")
    lines.append("\\end{equation*}")
    return "\n".join(lines)


def generate_dual_data(sense, c1, c2, constraints, sign1, sign2):
    dual_sense = "Minimiser" if sense == "Maximiser" else "Maximiser"
    m = len(constraints)
    dual_c = [b for (_, _, _, b) in constraints]

    # Détermination du signe des variables duales y_i
    dual_vars_signs = []
    for (_, _, op, _) in constraints:
        if op == "=":
            dual_vars_signs.append("libre")
        elif sense == "Maximiser":
            dual_vars_signs.append(">= 0" if op == "<=" else "<= 0")
        else:  # Minimiser
            dual_vars_signs.append(">= 0" if op == ">=" else "<= 0")

    # Détermination du sens des contraintes duales
    def dual_con_op(primal_sign):
        if primal_sign == "libre":
            return "="
        elif sense == "Maximiser":
            return ">=" if primal_sign == ">= 0" else "<="
        else:  # Minimiser
            return "<=" if primal_sign == ">= 0" else ">="

    op_con1 = dual_con_op(sign1)
    op_con2 = dual_con_op(sign2)

    a1_col = [a1 for (a1, _, _, _) in constraints]
    a2_col = [a2 for (_, a2, _, _) in constraints]

    return {
        "sense": dual_sense,
        "c": dual_c,
        "a1": a1_col,
        "a2": a2_col,
        "op1": op_con1,
        "op2": op_con2,
        "rhs1": c1,
        "rhs2": c2,
        "y_signs": dual_vars_signs
    }


def format_dual_expr_latex(coeffs):
    terms = []
    for i, val in enumerate(coeffs):
        if abs(val) > 1e-9:
            var = f"y_{{{i+1}}}"
            if not terms:
                if abs(val - 1) < 1e-9:
                    terms.append(var)
                elif abs(val + 1) < 1e-9:
                    terms.append(f"-{var}")
                else:
                    terms.append(f"{format_num(val)} {var}")
            else:
                sign = " + " if val > 0 else " - "
                aval = abs(val)
                coef_str = "" if abs(aval - 1) < 1e-9 else f"{format_num(aval)} "
                terms.append(f"{sign}{coef_str}{var}")
    return "".join(terms) if terms else "0"


def generate_dual_latex(dual_data):
    sense_str = "\\min" if dual_data["sense"] == "Minimiser" else "\\max"
    obj_str = format_dual_expr_latex(dual_data["c"])
    op1_tex = "\\ge" if dual_data["op1"] == ">=" else ("\\le" if dual_data["op1"] == "<=" else "=")
    op2_tex = "\\ge" if dual_data["op2"] == ">=" else ("\\le" if dual_data["op2"] == "<=" else "=")

    y_tex_list = []
    for i, s in enumerate(dual_data["y_signs"]):
        if s == ">= 0":
            y_tex_list.append(f"y_{{{i+1}}} \\ge 0")
        elif s == "<= 0":
            y_tex_list.append(f"y_{{{i+1}}} \\le 0")
        else:
            y_tex_list.append(f"y_{{{i+1}}} \\in \\mathbb{{R}}")

    lines = [
        "\\begin{equation*}",
        "\\begin{aligned}",
        f"& {sense_str} && W = {obj_str} \\\\",
        f"& \\text{{s.c.}} && {format_dual_expr_latex(dual_data['a1'])} {op1_tex} {format_num(dual_data['rhs1'])} \\\\",
        f"& && {format_dual_expr_latex(dual_data['a2'])} {op2_tex} {format_num(dual_data['rhs2'])} \\\\",
        f"& && {', '.join(y_tex_list)}",
        "\\end{aligned}",
        "\\end{equation*}"
    ]
    return "\n".join(lines)


def build_all_halfspaces(constraints, sign1, sign2):
    # Chaque demi-espace est représenté sous la forme a1*x1 + a2*x2 <= b
    halfspaces = []
    for (a1, a2, op, b) in constraints:
        if op == "<=":
            halfspaces.append((a1, a2, b))
        elif op == ">=":
            halfspaces.append((-a1, -a2, -b))
        elif op == "=":
            halfspaces.append((a1, a2, b))
            halfspaces.append((-a1, -a2, -b))

    if sign1 == ">= 0":
        halfspaces.append((-1.0, 0.0, 0.0))
    elif sign1 == "<= 0":
        halfspaces.append((1.0, 0.0, 0.0))

    if sign2 == ">= 0":
        halfspaces.append((0.0, -1.0, 0.0))
    elif sign2 == "<= 0":
        halfspaces.append((0.0, 1.0, 0.0))

    return halfspaces


def find_feasible_vertices(halfspaces, tol=1e-7):
    vertices = []
    for (a1, a2, b1), (c1, c2, b2) in itertools.combinations(halfspaces, 2):
        det = a1 * c2 - a2 * c1
        if abs(det) > 1e-9:
            x1 = (b1 * c2 - b2 * a2) / det
            x2 = (a1 * b2 - c1 * b1) / det
            # Vérification de la réalisabilité par rapport à tous les demi-espaces
            if all(h1 * x1 + h2 * x2 <= hb + tol for (h1, h2, hb) in halfspaces):
                # Éviter les doublons
                if not any(np.hypot(x1 - vx, x2 - vy) < 1e-6 for (vx, vy) in vertices):
                    vertices.append((x1, x2))
    return vertices


def solve_lp_exact(sense, c1, c2, constraints, sign1, sign2):
    # Utilisation de scipy.optimize.linprog (HiGHS) pour le diagnostic exact
    c_vec = [-c1, -c2] if sense == "Maximiser" else [c1, c2]
    A_ub, b_ub, A_eq, b_eq = [], [], [], []

    for (a1, a2, op, b) in constraints:
        if op == "<=":
            A_ub.append([a1, a2])
            b_ub.append(b)
        elif op == ">=":
            A_ub.append([-a1, -a2])
            b_ub.append(-b)
        elif op == "=":
            A_eq.append([a1, a2])
            b_eq.append(b)

    def get_bound(s):
        if s == ">= 0":
            return (0, None)
        elif s == "<= 0":
            return (None, 0)
        return (None, None)

    bounds = [get_bound(sign1), get_bound(sign2)]

    res = linprog(
        c=c_vec,
        A_ub=A_ub if A_ub else None,
        b_ub=b_ub if b_ub else None,
        A_eq=A_eq if A_eq else None,
        b_eq=b_eq if b_eq else None,
        bounds=bounds,
        method="highs"
    )

    halfspaces = build_all_halfspaces(constraints, sign1, sign2)
    vertices = find_feasible_vertices(halfspaces)

    # Test de bornitude du domaine réalisable (même si l'objectif est borné)
    # On teste max x1, min x1, max x2, min x2 sur le polyèdre
    domain_bounded = True
    for test_c in [[1, 0], [-1, 0], [0, 1], [0, -1]]:
        r_test = linprog(
            c=test_c,
            A_ub=A_ub if A_ub else None,
            b_ub=b_ub if b_ub else None,
            A_eq=A_eq if A_eq else None,
            b_eq=b_eq if b_eq else None,
            bounds=bounds,
            method="highs"
        )
        if r_test.status == 3:  # Non borné
            domain_bounded = False
            break

    status_info = {
        "scipy_status": res.status,
        "domain_bounded": domain_bounded,
        "vertices": vertices,
        "halfspaces": halfspaces,
        "opt_x": None,
        "opt_z": None,
        "multiple_optima": False,
        "optimal_vertices": []
    }

    if res.status == 0:
        opt_z = c1 * res.x[0] + c2 * res.x[1]
        status_info["opt_x"] = (float(res.x[0]), float(res.x[1]))
        status_info["opt_z"] = float(opt_z)

        # Détection d'une infinité de solutions optimales (plusieurs sommets atteignent opt_z)
        opt_verts = [
            v for v in vertices
            if abs((c1 * v[0] + c2 * v[1]) - opt_z) < 1e-5
        ]
        status_info["optimal_vertices"] = opt_verts
        if len(opt_verts) >= 2:
            status_info["multiple_optima"] = True

    return status_info


def sort_polygon_vertices(vertices):
    if len(vertices) < 3:
        return vertices
    cx = sum(v[0] for v in vertices) / len(vertices)
    cy = sum(v[1] for v in vertices) / len(vertices)
    return sorted(vertices, key=lambda v: np.arctan2(v[1] - cy, v[0] - cx))


# --- INTERFACE UTILISATEUR ---
st.title("Résolution Graphique de Programmation Linéaire (2 Variables)")

with st.sidebar:
    st.header("1. Définition du Problème")
    sense = st.radio("Sens de l'optimisation :", ["Maximiser", "Minimiser"], horizontal=True)

    st.subheader("Fonction Objectif $Z$")
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        c1 = st.number_input("Coeff. $c_1$ ($x_1$)", value=3.0, step=0.5)
    with col_c2:
        c2 = st.number_input("Coeff. $c_2$ ($x_2$)", value=2.0, step=0.5)

    st.subheader("Contraintes")
    num_constraints = st.number_input("Nombre de contraintes", min_value=1, max_value=10, value=3, step=1)

    default_cons = [
        (2.0, 1.0, "<=", 18.0),
        (2.0, 3.0, "<=", 42.0),
        (3.0, 1.0, "<=", 24.0)
    ]

    constraints = []
    for i in range(int(num_constraints)):
        st.markdown(f"**Contrainte {i+1}**")
        d_a1, d_a2, d_op, d_b = default_cons[i] if i < len(default_cons) else (1.0, 1.0, "<=", 10.0)
        c_a1, c_a2, c_op, c_b = st.columns([1.2, 1.2, 1.1, 1.3])
        with c_a1:
            a1 = st.number_input(f"$a_{{{i+1}1}}$", value=d_a1, step=0.5, key=f"a1_{i}")
        with c_a2:
            a2 = st.number_input(f"$a_{{{i+1}2}}$", value=d_a2, step=0.5, key=f"a2_{i}")
        with c_op:
            op = st.selectbox("Op.", ["<=", ">=", "="], index=["<=", ">=", "="].index(d_op), key=f"op_{i}")
        with c_b:
            b = st.number_input(f"$b_{{{i+1}}}$", value=d_b, step=1.0, key=f"b_{i}")
        constraints.append((a1, a2, op, b))

    st.subheader("Contraintes de signe")
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        sign1 = st.selectbox("Signe de $x_1$", [">= 0", "<= 0", "libre"], index=0)
    with col_s2:
        sign2 = st.selectbox("Signe de $x_2$", [">= 0", "<= 0", "libre"], index=0)

# --- CALCULS ---
sol = solve_lp_exact(sense, c1, c2, constraints, sign1, sign2)
dual_data = generate_dual_data(sense, c1, c2, constraints, sign1, sign2)

# --- AFFICHAGE PRINCIPAL ---
tab_graph, tab_latex = st.tabs(["Résolution Graphique & Analyse", "Formulation Primal / Dual & Export LaTeX"])

with tab_graph:
    col_plot, col_ctrl = st.columns([2.3, 1])

    with col_ctrl:
        st.subheader("2. Exploration de l'Objectif")

        # Détermination intelligente des bornes du slider Z
        if sol["vertices"]:
            z_vals = [c1 * vx + c2 * vy for (vx, vy) in sol["vertices"]]
            z_min_v, z_max_v = min(z_vals), max(z_vals)
            span = max(abs(z_max_v - z_min_v), 10.0)
            slider_min = float(np.floor(z_min_v - 0.3 * span))
            slider_max = float(np.ceil(z_max_v + 0.3 * span))
        else:
            slider_min, slider_max = -20.0, 50.0

        if slider_min >= slider_max:
            slider_max = slider_min + 10.0

        default_z = round((slider_min + slider_max) / 2.0, 1)
        z_slider = st.slider(
            "Valeur de la fonction objectif $Z$ :",
            min_value=slider_min,
            max_value=slider_max,
            value=default_z,
            step=0.5,
            help="Déplacez ce curseur pour faire glisser la droite d'iso-valeur Z = c1*x1 + c2*x2."
        )

        st.divider()
        st.subheader("3. Résultat & Diagnostic")

        if "show_result" not in st.session_state:
            st.session_state.show_result = False

        if st.button("🎯 Visualiser le résultat optimal", type="primary", use_container_width=True):
            st.session_state.show_result = True

        if st.session_state.show_result:
            status = sol["scipy_status"]
            if status == 2:
                st.error("**Problème infaisable (Aucune solution)** : Le domaine réalisable est vide, les contraintes sont incompatibles.")
            elif status == 3:
                st.warning("**Problème non borné** : La fonction objectif peut croître (ou décroître) indéfiniment dans le domaine réalisable.")
            elif status == 0:
                opt_x1, opt_x2 = sol["opt_x"]
                opt_z = sol["opt_z"]

                if sol["domain_bounded"]:
                    st.info("ℹ️ Le domaine réalisable est **borné** (polytope fermé).")
                else:
                    st.info("ℹ️ Le domaine réalisable est **non borné**, mais la fonction objectif admet un optimum fini.")

                if sol["multiple_optima"]:
                    st.success("**Infinité de solutions optimales** (arête optimale parallèle à la fonction objectif).")
                    verts_str = " et ".join([f"({format_num(vx)}, {format_num(vy)})" for vx, vy in sol["optimal_vertices"]])
                    st.markdown(f"- **Sommets optimaux :** {verts_str}")
                else:
                    st.success("**Solution optimale unique trouvée !**")

                st.metric(label="Valeur optimale $Z^*$", value=format_num(opt_z))
                c_res1, c_res2 = st.columns(2)
                c_res1.metric(label="$x_1^*$", value=format_num(opt_x1))
                c_res2.metric(label="$x_2^*$", value=format_num(opt_x2))
            else:
                st.error(f"Erreur numérique lors de la résolution (code {status}).")

    with col_plot:
        # Détermination de la fenêtre d'affichage (bounding box)
        pts_x = [v[0] for v in sol["vertices"]] + [0.0]
        pts_y = [v[1] for v in sol["vertices"]] + [0.0]
        for (a1, a2, op, b) in constraints:
            if abs(a1) > 1e-9:
                pts_x.append(b / a1)
            if abs(a2) > 1e-9:
                pts_y.append(b / a2)

        x_min_plot = min(-1.0, min(pts_x) - 2.0)
        x_max_plot = max(10.0, max(pts_x) + 2.0)
        y_min_plot = min(-1.0, min(pts_y) - 2.0)
        y_max_plot = max(10.0, max(pts_y) + 2.0)

        # Ajout d'une boîte englobante virtuelle pour tracer le domaine même s'il est non borné
        box_halfspaces = sol["halfspaces"] + [
            (1.0, 0.0, x_max_plot),
            (-1.0, 0.0, -x_min_plot),
            (0.0, 1.0, y_max_plot),
            (0.0, -1.0, -y_min_plot)
        ]
        poly_verts = sort_polygon_vertices(find_feasible_vertices(box_halfspaces))

        fig = go.Figure()

        # 1. Tracé de la région réalisable
        if len(poly_verts) >= 3:
            px = [v[0] for v in poly_verts] + [poly_verts[0][0]]
            py = [v[1] for v in poly_verts] + [poly_verts[0][1]]
            fig.add_trace(go.Scatter(
                x=px, y=py,
                fill="toself",
                fillcolor="rgba(46, 204, 113, 0.25)",
                line=dict(color="rgba(39, 174, 96, 0.8)", width=2),
                name="Domaine réalisable"
            ))
        elif len(poly_verts) == 2:
            fig.add_trace(go.Scatter(
                x=[poly_verts[0][0], poly_verts[1][0]],
                y=[poly_verts[0][1], poly_verts[1][1]],
                mode="lines",
                line=dict(color="rgba(39, 174, 96, 0.9)", width=4),
                name="Domaine réalisable (Segment)"
            ))

        # 2. Tracé des droites de contraintes
        x_grid = np.linspace(x_min_plot, x_max_plot, 400)
        colors = ["#1f77b4", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]

        for idx, (a1, a2, op, b) in enumerate(constraints):
            col = colors[idx % len(colors)]
            label = f"C{idx+1}: {format_num(a1)}x₁ + {format_num(a2)}x₂ {op} {format_num(b)}"
            if abs(a2) > 1e-9:
                y_vals = (b - a1 * x_grid) / a2
                fig.add_trace(go.Scatter(
                    x=x_grid, y=y_vals, mode="lines",
                    line=dict(color=col, width=1.8),
                    name=label
                ))
            elif abs(a1) > 1e-9:
                x_val = b / a1
                fig.add_trace(go.Scatter(
                    x=[x_val, x_val], y=[y_min_plot, y_max_plot], mode="lines",
                    line=dict(color=col, width=1.8),
                    name=label
                ))

        # 3. Sommets du domaine réalisable
        if sol["vertices"]:
            fig.add_trace(go.Scatter(
                x=[v[0] for v in sol["vertices"]],
                y=[v[1] for v in sol["vertices"]],
                mode="markers+text",
                marker=dict(size=8, color="#2c3e50"),
                text=[f"({format_num(v[0])}, {format_num(v[1])})" for v in sol["vertices"]],
                textposition="top right",
                name="Sommets réalisables"
            ))

        # 4. Droite de la fonction objectif (pilotée par le slider)
        if abs(c2) > 1e-9:
            y_obj = (z_slider - c1 * x_grid) / c2
            fig.add_trace(go.Scatter(
                x=x_grid, y=y_obj, mode="lines",
                line=dict(color="crimson", width=2.5, dash="dash"),
                name=f"Objectif Z = {format_num(z_slider)}"
            ))
        elif abs(c1) > 1e-9:
            x_obj = z_slider / c1
            fig.add_trace(go.Scatter(
                x=[x_obj, x_obj], y=[y_min_plot, y_max_plot], mode="lines",
                line=dict(color="crimson", width=2.5, dash="dash"),
                name=f"Objectif Z = {format_num(z_slider)}"
            ))

        # 5. Affichage du point / segment optimal si bouton cliqué
        if st.session_state.show_result and sol["scipy_status"] == 0:
            if sol["multiple_optima"] and len(sol["optimal_vertices"]) >= 2:
                ov = sol["optimal_vertices"]
                fig.add_trace(go.Scatter(
                    x=[v[0] for v in ov], y=[v[1] for v in ov],
                    mode="lines+markers",
                    line=dict(color="gold", width=5),
                    marker=dict(size=12, color="red", symbol="star"),
                    name=f"Arête optimale (Z* = {format_num(sol['opt_z'])})"
                ))
            else:
                ox, oy = sol["opt_x"]
                fig.add_trace(go.Scatter(
                    x=[ox], y=[oy],
                    mode="markers+text",
                    marker=dict(size=14, color="red", symbol="star"),
                    text=[f"Optimum ({format_num(ox)}, {format_num(oy)})"],
                    textposition="bottom right",
                    name=f"Optimum Z* = {format_num(sol['opt_z'])}"
                ))

        fig.update_layout(
            xaxis=dict(range=[x_min_plot, x_max_plot], title="x₁", zeroline=True, zerolinewidth=2, zerolinecolor="black"),
            yaxis=dict(range=[y_min_plot, y_max_plot], title="x₂", zeroline=True, zerolinewidth=2, zerolinecolor="black"),
            height=600,
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig, use_container_width=True)

with tab_latex:
    st.subheader("Formulation Mathématique & Export LaTeX")
    col_p, col_d = st.columns(2)

    primal_tex = generate_primal_latex(sense, c1, c2, constraints, sign1, sign2)
    dual_tex = generate_dual_latex(dual_data)

    with col_p:
        st.markdown("### Problème Primal")
        st.latex(primal_tex.replace("\\begin{equation*}", "").replace("\\end{equation*}", ""))
        st.markdown("**Code LaTeX (Primal) :**")
        st.code(primal_tex, language="latex")
        st.download_button(
            label="📥 Télécharger Primal (.tex)",
            data=primal_tex,
            file_name="primal_pl.tex",
            mime="text/plain"
        )

    with col_d:
        st.markdown("### Problème Dual")
        st.latex(dual_tex.replace("\\begin{equation*}", "").replace("\\end{equation*}", ""))
        st.markdown("**Code LaTeX (Dual) :**")
        st.code(dual_tex, language="latex")
        st.download_button(
            label="📥 Télécharger Dual (.tex)",
            data=dual_tex,
            file_name="dual_pl.tex",
            mime="text/plain"
        )

    st.divider()
    full_tex = f"% Problème Primal\n{primal_tex}\n\n% Problème Dual\n{dual_tex}"
    st.download_button(
        label="📦 Télécharger Primal + Dual en un seul fichier (.tex)",
        data=full_tex,
        file_name="modele_pl_complet.tex",
        mime="text/plain"
    )