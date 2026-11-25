import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from scipy.optimize import minimize

st.set_page_config(page_title="Otimizador de Caixa (Cálculo II)", layout="wide")


def area_total(x: float, y: float, z: float) -> float:
    return 2.0 * (x * y + x * z + y * z)


def custo_total(x: float, y: float, z: float, custo_m2: float) -> float:
    return custo_m2 * area_total(x, y, z)


def resolver_analitico(v0: float, z_max: float, custo_m2: float) -> dict:
    lado_cubo = v0 ** (1.0 / 3.0)
    area_cubo = area_total(lado_cubo, lado_cubo, lado_cubo)
    custo_cubo = custo_m2 * area_cubo

    if z_max >= lado_cubo:
        x_opt = y_opt = z_opt = lado_cubo
        regime = "Altura máxima não limita o cubo"
    else:
        z_opt = z_max
        x_opt = y_opt = np.sqrt(v0 / z_max)
        regime = "Altura máxima ativa (z = z_max, base quadrada)"

    area_opt = area_total(x_opt, y_opt, z_opt)
    custo_opt = custo_m2 * area_opt

    return {
        "regime": regime,
        "lado_cubo": lado_cubo,
        "area_cubo": area_cubo,
        "custo_cubo": custo_cubo,
        "x_opt": x_opt,
        "y_opt": y_opt,
        "z_opt": z_opt,
        "area_opt": area_opt,
        "custo_opt": custo_opt,
    }


def resolver_numerico(v0: float, z_max: float, custo_m2: float) -> dict:
    def obj(vars_3d):
        x, y, z = vars_3d
        return custo_total(x, y, z, custo_m2)

    restricoes = [
        {"type": "eq", "fun": lambda vars_3d: vars_3d[0] * vars_3d[1] * vars_3d[2] - v0},
        {"type": "ineq", "fun": lambda vars_3d: z_max - vars_3d[2]},
    ]
    limites = [(0.01, 10.0), (0.01, 10.0), (0.01, max(0.02, z_max))]
    chute = [v0 ** (1.0 / 3.0), v0 ** (1.0 / 3.0), min(v0 ** (1.0 / 3.0), z_max)]

    res = minimize(
        obj,
        x0=chute,
        method="SLSQP",
        bounds=limites,
        constraints=restricoes,
        options={"ftol": 1e-12, "maxiter": 500},
    )
    x_n, y_n, z_n = res.x
    return {
        "x_num": x_n,
        "y_num": y_n,
        "z_num": z_n,
        "area_num": area_total(x_n, y_n, z_n),
        "custo_num": res.fun,
        "sucesso": res.success,
    }


st.title("Otimização de Caixa Fechada — Cálculo II")
st.caption("Ajuste os parâmetros na barra lateral para ver a mudança dinâmica de dimensões, área e custo.")

with st.sidebar:
    st.header("Parâmetros de Entrada")
    volume_litros = st.slider("Volume útil V0 (Litros)", min_value=5.0, max_value=300.0, value=64.0, step=1.0)
    z_max_cm = st.slider("Altura máxima z_max (cm)", min_value=5.0, max_value=100.0, value=25.0, step=0.5)
    custo_m2 = st.slider("Custo do papelão (R$ / m²)", min_value=2.0, max_value=50.0, value=12.0, step=0.5)

    st.divider()
    st.subheader("Caixa Base de Comparação (cm)")
    x_base_cm = st.number_input("Base: comprimento x (cm)", min_value=1.0, max_value=300.0, value=80.0, step=1.0)
    y_base_cm = st.number_input("Base: largura y (cm)", min_value=1.0, max_value=300.0, value=40.0, step=1.0)
    z_base_cm = st.number_input("Base: altura z (cm)", min_value=1.0, max_value=300.0, value=20.0, step=1.0)

v0 = volume_litros / 1000.0
z_max = z_max_cm / 100.0

ana = resolver_analitico(v0, z_max, custo_m2)
num = resolver_numerico(v0, z_max, custo_m2)

x_b, y_b, z_b = x_base_cm / 100.0, y_base_cm / 100.0, z_base_cm / 100.0
vol_base_l = x_b * y_b * z_b * 1000.0
area_base = area_total(x_b, y_b, z_b)
custo_base = custo_m2 * area_base

economia_abs = custo_base - ana["custo_opt"]
economia_pct = (economia_abs / custo_base * 100.0) if custo_base > 0 else 0.0

st.info(f"**Regime atual:** {ana['regime']} — Cubo sem limite teria **{ana['lado_cubo']*100:.2f} cm** de lado.")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Dimensão Ótima (x · y · z)", f"{ana['x_opt']*100:.1f} × {ana['y_opt']*100:.1f} × {ana['z_opt']*100:.1f} cm")
col2.metric("Área Ótima de Papelão", f"{ana['area_opt']:.4f} m²")
col3.metric("Custo Ótimo", f"R$ {ana['custo_opt']:.2f}")
col4.metric("Economia vs. Base", f"{economia_pct:.2f}%", f"R$ {economia_abs:.2f}")

st.caption(
    f"Comparação SLSQP: {num['x_num']*100:.2f} × {num['y_num']*100:.2f} × {num['z_num']*100:.2f} cm | "
    f"Área: {num['area_num']:.4f} m² | Volume da caixa base: {vol_base_l:.1f} L (Custo base: R$ {custo_base:.2f})"
)

# Gráfico dinâmico de área em função de x na fronteira ativa z = z_opt e y = V0 / (x * z_opt)
z_ref = ana["z_opt"]
x_min_plot = max(0.05, ana["x_opt"] * 0.4)
x_max_plot = max(0.50, ana["x_opt"] * 2.2)
x_grid = np.linspace(x_min_plot, x_max_plot, 300)
y_grid = v0 / (x_grid * z_ref)
area_grid = np.array([area_total(x, y, z_ref) for x, y in zip(x_grid, y_grid)])

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(x_grid * 100, area_grid, label=f"Área com z = {z_ref*100:.1f} cm e y = V0/(x·z)")
ax.scatter([ana["x_opt"] * 100], [ana["area_opt"]], zorder=5, label=f"Ótimo: x = {ana['x_opt']*100:.1f} cm ({ana['area_opt']:.4f} m²)")
ax.set_xlabel("Comprimento x (cm)")
ax.set_ylabel("Área Total (m²)")
ax.set_title("Variação da Área Total em Função de x na Altura Ótima Atual")
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend()
st.pyplot(fig)
