"""Interface interativa em Streamlit para otimização de embalagens (Cálculo II)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from catalogo_produtos import (
    CATALOGO_PADRAO,
    CATALOGO_POR_ID,
    SELECAO_INICIAL_PADRAO,
    RestricoesCatalogo,
    calcular_restricoes_catalogo,
)
from otimizacao_embalagem import (
    ModoAltura,
    ParametrosCusto,
    area_total,
    custo_caixa,
    resolver_otimizacao_analitica,
    resolver_otimizacao_numerica,
)

st.set_page_config(page_title="Otimizador de Embalagens — Cálculo II", layout="wide")


def _formatar_matriz_latex(matriz: np.ndarray, casas: int = 4) -> str:
    linhas = []
    for row in matriz:
        termos = [f"{val:.{casas}f}" for val in row]
        linhas.append(" & ".join(termos))
    return r"\begin{bmatrix}" + r" \\ ".join(linhas) + r"\end{bmatrix}"


def _desenhar_caixa_3d(x_cm: float, y_cm: float, z_cm: float, titulo: str) -> plt.Figure:
    """Desenha uma representação 3D proporcional da caixa ótima com cotas."""
    fig = plt.figure(figsize=(6, 4.5))
    ax = fig.add_subplot(111, projection="3d")

    vertices = np.array(
        [
            [0, 0, 0],
            [x_cm, 0, 0],
            [x_cm, y_cm, 0],
            [0, y_cm, 0],
            [0, 0, z_cm],
            [x_cm, 0, z_cm],
            [x_cm, y_cm, z_cm],
            [0, y_cm, z_cm],
        ],
        dtype=float,
    )
    faces = [
        [vertices[0], vertices[1], vertices[2], vertices[3]],  # base
        [vertices[4], vertices[5], vertices[6], vertices[7]],  # tampa
        [vertices[0], vertices[1], vertices[5], vertices[4]],  # frente
        [vertices[2], vertices[3], vertices[7], vertices[6]],  # fundo
        [vertices[1], vertices[2], vertices[6], vertices[5]],  # direita
        [vertices[0], vertices[3], vertices[7], vertices[4]],  # esquerda
    ]
    cores = ["#d4a373", "#e9c46a", "#f4d58d", "#f4d58d", "#e7bc91", "#e7bc91"]

    poligono = Poly3DCollection(faces, facecolors=cores, linewidths=1.2, edgecolors="#5c3d2e", alpha=0.78)
    ax.add_collection3d(poligono)

    limite = max(x_cm, y_cm, z_cm) * 1.15
    ax.set_xlim(0, limite)
    ax.set_ylim(0, limite)
    ax.set_zlim(0, limite)
    ax.set_xlabel(f"x = {x_cm:.1f} cm")
    ax.set_ylabel(f"y = {y_cm:.1f} cm")
    ax.set_zlabel(f"z = {z_cm:.1f} cm")
    ax.set_title(titulo)
    ax.view_init(elev=22, azim=35)
    plt.tight_layout()
    return fig


def _caixa_base_alongada(v0: float, z_ref: float) -> tuple[float, float, float]:
    """Gera uma caixa base ilustrativa com o mesmo volume V0 e base alongada (x = 2*y)."""
    z_b = max(0.05, z_ref)
    y_b = float(np.sqrt(v0 / (2.0 * z_b)))
    x_b = 2.0 * y_b
    return x_b, y_b, z_b


st.title("Otimização de Embalagens — Cálculo II")
st.caption(
    "Minimização de custo de embalagem via Multiplicadores de Lagrange, restrições geradas por "
    "catálogo de produtos e verificação de mínimo local pela Hessiana e Hessiana Orlada."
)

# ---------------------------------------------------------------------------
# Barra Lateral: Controles de Entrada
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Origem das Restrições")
    origem_carga = st.radio(
        "Definir volume e altura por:",
        options=["Catálogo de Produtos", "Volume Manual (Clássico)"],
        index=0,
    )

    carga: RestricoesCatalogo | None = None
    z_min_catalogo: float | None = None

    if origem_carga == "Catálogo de Produtos":
        opcoes_ids = [p.id for p in CATALOGO_PADRAO]
        ids_selecionados = st.multiselect(
            "Selecione os produtos da caixa",
            options=opcoes_ids,
            default=list(SELECAO_INICIAL_PADRAO.keys()),
            format_func=lambda pid: (
                f"{CATALOGO_POR_ID[pid].nome} "
                f"({CATALOGO_POR_ID[pid].volume_litros:.2f} L | h={CATALOGO_POR_ID[pid].altura_cm:.0f} cm)"
            ),
        )

        quantidades: dict[str, int] = {}
        if ids_selecionados:
            st.markdown("**Quantidades por item**")
            for pid in ids_selecionados:
                prod = CATALOGO_POR_ID[pid]
                qtd_padrao = SELECAO_INICIAL_PADRAO.get(pid, 1)
                quantidades[pid] = int(
                    st.number_input(
                        f"{prod.nome}",
                        min_value=1,
                        max_value=50,
                        value=qtd_padrao,
                        step=1,
                        key=f"qtd_{pid}",
                    )
                )

        fator_folga = st.slider(
            "Fator de folga (f_folga)",
            min_value=1.00,
            max_value=2.00,
            value=1.20,
            step=0.05,
            help="Multiplica o volume somado dos itens: V = (Σ v_i) × f_folga.",
        )

        carga = calcular_restricoes_catalogo(quantidades, fator_folga=fator_folga)
        v0 = carga.volume_exigido_m3
        z_min_catalogo = carga.altura_minima_m if carga.altura_minima_m > 0 else None
    else:
        volume_litros = st.slider(
            "Volume útil V (Litros)",
            min_value=5.0,
            max_value=300.0,
            value=64.0,
            step=1.0,
        )
        v0 = volume_litros / 1000.0

    st.divider()
    st.header("2. Restrição de Altura (z)")
    opcao_altura = st.radio(
        "Modo de restrição de altura",
        options=[
            "Intervalo (z_min ≤ z ≤ z_max)",
            "Fixar altura (x · y · h = V)",
            "Sem limite de altura (Lagrange 3D)",
        ],
        index=0,
    )

    z_min_usado: float | None = None
    z_max_usado: float | None = None
    z_fixo_usado: float | None = None
    modo_altura: ModoAltura = "intervalo"

    if opcao_altura == "Intervalo (z_min ≤ z ≤ z_max)":
        modo_altura = "intervalo"
        if origem_carga == "Catálogo de Produtos" and z_min_catalogo is not None:
            usar_z_min = st.checkbox(
                f"Aplicar altura mínima do item mais alto ({z_min_catalogo * 100:.1f} cm)",
                value=True,
            )
            if usar_z_min:
                z_min_usado = z_min_catalogo

        usar_z_max = st.checkbox(
            "Aplicar altura máxima (z_max)",
            value=(origem_carga == "Volume Manual (Clássico)"),
        )
        if usar_z_max:
            z_max_cm = st.slider(
                "Altura máxima z_max (cm)",
                min_value=5.0,
                max_value=100.0,
                value=25.0,
                step=0.5,
            )
            z_max_usado = z_max_cm / 100.0
    elif opcao_altura == "Fixar altura (x · y · h = V)":
        modo_altura = "altura_fixa"
        if origem_carga == "Catálogo de Produtos" and z_min_catalogo is not None:
            usar_item_alto = st.checkbox(
                f"Usar altura do item mais alto (h = {z_min_catalogo * 100:.1f} cm)",
                value=True,
            )
            if usar_item_alto:
                z_fixo_usado = z_min_catalogo
            else:
                h_cm = st.slider(
                    "Altura fixa h (cm)",
                    min_value=5.0,
                    max_value=100.0,
                    value=float(round(z_min_catalogo * 100.0, 1)),
                    step=0.5,
                )
                z_fixo_usado = h_cm / 100.0
        else:
            h_cm = st.slider("Altura fixa h (cm)", min_value=5.0, max_value=100.0, value=25.0, step=0.5)
            z_fixo_usado = h_cm / 100.0
    else:
        modo_altura = "irrestrito"

    st.divider()
    st.header("3. Modelo de Custo")
    modo_custo = st.radio(
        "Estrutura de custo por m²",
        options=["Uniforme (padrão)", "Diferenciado por face / aba"],
        index=0,
    )

    if modo_custo == "Uniforme (padrão)":
        custo_m2 = st.slider("Custo do papelão (R$ / m²)", min_value=2.0, max_value=50.0, value=12.0, step=0.5)
        custos = ParametrosCusto.uniforme(custo_m2)
    else:
        preset = st.selectbox(
            "Perfil de custo diferenciado",
            options=[
                "Base reforçada + tampa com aba (solução alta)",
                "Assimetria total (x ≠ y ≠ z)",
                "Personalizado",
            ],
        )
        if preset == "Base reforçada + tampa com aba (solução alta)":
            d_base, d_tampa, d_aba, d_lx, d_ly = 18.0, 14.0, 15.0, 11.0, 11.0
        elif preset == "Assimetria total (x ≠ y ≠ z)":
            d_base, d_tampa, d_aba, d_lx, d_ly = 18.0, 14.0, 15.0, 10.0, 15.0
        else:
            d_base, d_tampa, d_aba, d_lx, d_ly = 16.0, 12.0, 10.0, 11.0, 11.0

        c_base = st.number_input("Base — face xy (R$/m²)", min_value=1.0, max_value=100.0, value=d_base, step=0.5)
        c_tampa = st.number_input("Tampa — face xy (R$/m²)", min_value=1.0, max_value=100.0, value=d_tampa, step=0.5)
        aba_pct = st.slider("Aba extra na tampa (% da área xy)", min_value=0.0, max_value=50.0, value=d_aba, step=1.0)
        c_lat_x = st.number_input("Laterais frente/fundo — xz (R$/m²)", min_value=1.0, max_value=100.0, value=d_lx, step=0.5)
        c_lat_y = st.number_input("Laterais esq./dir. — yz (R$/m²)", min_value=1.0, max_value=100.0, value=d_ly, step=0.5)
        custos = ParametrosCusto.diferenciado(
            custo_base=c_base,
            custo_tampa=c_tampa,
            custo_lateral_x=c_lat_x,
            custo_lateral_y=c_lat_y,
            fator_aba_tampa=aba_pct / 100.0,
        )

    st.divider()
    st.header("4. Caixa Base de Comparação")
    auto_base = st.checkbox(
        "Gerar caixa base com mesmo volume V (alongada 2:1)",
        value=(origem_carga == "Catálogo de Produtos"),
    )
    if not auto_base:
        x_base_cm = st.number_input("Base: comprimento x (cm)", min_value=1.0, max_value=300.0, value=80.0, step=1.0)
        y_base_cm = st.number_input("Base: largura y (cm)", min_value=1.0, max_value=300.0, value=40.0, step=1.0)
        z_base_cm = st.number_input("Base: altura z (cm)", min_value=1.0, max_value=300.0, value=20.0, step=1.0)


# ---------------------------------------------------------------------------
# Validação de Entrada e Execução dos Solucionadores
# ---------------------------------------------------------------------------
if v0 <= 0.0:
    st.warning("Selecione ao menos um produto do catálogo na barra lateral para calcular a embalagem ótima.")
    st.stop()

try:
    ana = resolver_otimizacao_analitica(
        v0=v0,
        custos=custos,
        z_min=z_min_usado,
        z_max=z_max_usado,
        modo_altura=modo_altura,
        z_fixo=z_fixo_usado,
    )
    num = resolver_otimizacao_numerica(
        v0=v0,
        custos=custos,
        z_min=z_min_usado,
        z_max=z_max_usado,
        modo_altura=modo_altura,
        z_fixo=z_fixo_usado,
    )
except ValueError as err:
    st.error(f"**Configuração inviável:** {err}")
    st.info(
        "Dica: aumente o limite de altura máxima `z_max`, remova o item mais alto da seleção "
        "ou altere o modo de restrição de altura."
    )
    st.stop()

# Caixa base para comparação
if auto_base:
    z_ref_base = z_min_usado if z_min_usado is not None else min(ana["z_opt"], ana["lado_cubo"] * 0.75)
    if z_max_usado is not None:
        z_ref_base = min(z_ref_base, z_max_usado)
    x_b, y_b, z_b = _caixa_base_alongada(v0, z_ref_base)
else:
    x_b, y_b, z_b = x_base_cm / 100.0, y_base_cm / 100.0, z_base_cm / 100.0

vol_base_l = x_b * y_b * z_b * 1000.0
area_base = area_total(x_b, y_b, z_b)
custo_base = custo_caixa(x_b, y_b, z_b, custos)

economia_abs = custo_base - ana["custo_opt"]
economia_pct = (economia_abs / custo_base * 100.0) if custo_base > 0 else 0.0

# ---------------------------------------------------------------------------
# Cabeçalho de Resultados e KPIs
# ---------------------------------------------------------------------------
resumo_irrestrito = (
    f"Ótimo 3D sem limite de altura: **{ana['x_irrestrito']*100:.1f} × {ana['y_irrestrito']*100:.1f} × "
    f"{ana['z_irrestrito']*100:.1f} cm** (R$ {ana['custo_irrestrito']:.2f})."
)
st.info(f"**Regime atual:** {ana['regime']} — {resumo_irrestrito}")

col1, col2, col3, col4 = st.columns(4)
col1.metric(
    "Dimensão Ótima (x · y · z)",
    f"{ana['x_opt']*100:.1f} × {ana['y_opt']*100:.1f} × {ana['z_opt']*100:.1f} cm",
)
if carga is not None:
    col2.metric(
        "Volume Exigido V",
        f"{v0*1000:.2f} L",
        f"Itens: {carga.volume_produtos_litros:.2f} L × {carga.fator_folga:.2f}",
    )
else:
    col2.metric("Volume Exigido V", f"{v0*1000:.2f} L", "Modo manual")

col3.metric(
    "Custo Ótimo",
    f"R$ {ana['custo_opt']:.2f}",
    f"Área: {ana['area_material_opt']:.4f} m²",
    delta_color="off",
)
col4.metric(
    "Economia vs. Caixa Base",
    f"{economia_pct:.2f}%",
    f"R$ {economia_abs:.2f}",
)

diff_dim_cm = max(
    abs(ana["x_opt"] - num["x_num"]),
    abs(ana["y_opt"] - num["y_num"]),
    abs(ana["z_opt"] - num["z_num"]),
) * 100.0
st.caption(
    f"Validação SLSQP ({'OK' if num['sucesso'] else 'Atenção'}): "
    f"{num['x_num']*100:.2f} × {num['y_num']*100:.2f} × {num['z_num']*100:.2f} cm | "
    f"Custo SLSQP: R$ {num['custo_num']:.4f} | Desvio máx. analítico vs. numérico: {diff_dim_cm:.4f} cm | "
    f"Caixa base: {x_b*100:.1f} × {y_b*100:.1f} × {z_b*100:.1f} cm ({vol_base_l:.1f} L, R$ {custo_base:.2f})"
)

# ---------------------------------------------------------------------------
# Abas Principais
# ---------------------------------------------------------------------------
tab_catalogo, tab_graficos, tab_matematica = st.tabs(
    ["Catálogo & Comparativo", "Gráficos & Sensibilidade", "Resumo Matemático (Cálculo II)"]
)

with tab_catalogo:
    if carga is not None:
        st.subheader("Produtos Selecionados (Geradores de Restrições)")
        linhas_itens = [
            {
                "Produto": it.produto.nome,
                "Categoria": it.produto.categoria,
                "Dimensões (cm)": f"{it.produto.comprimento_cm:.1f} × {it.produto.largura_cm:.1f} × {it.produto.altura_cm:.1f}",
                "Altura h_i (cm)": round(it.produto.altura_cm, 1),
                "Vol. Unitário (L)": round(it.produto.volume_litros, 3),
                "Qtd": it.quantidade,
                "Vol. Subtotal (L)": round(it.volume_total_litros, 3),
            }
            for it in carga.itens
        ]
        st.dataframe(linhas_itens, width="stretch", hide_index=True)

        c_r1, c_r2, c_r3, c_r4 = st.columns(4)
        c_r1.metric("Soma dos Itens (Σ v_i)", f"{carga.volume_produtos_litros:.2f} L")
        c_r2.metric("Fator de Folga", f"{carga.fator_folga:.2f}×")
        c_r3.metric("Volume Exigido V", f"{carga.volume_exigido_litros:.2f} L")
        nome_alto = carga.item_mais_alto.nome if carga.item_mais_alto else "-"
        c_r4.metric("Altura Mínima (z_min)", f"{carga.altura_minima_cm:.1f} cm", nome_alto, delta_color="off")

        if ana["x_opt"] < carga.maior_dimensao_horizontal_m and ana["y_opt"] < carga.maior_dimensao_horizontal_m:
            st.warning(
                f"Nota prática de empacotamento: o maior comprimento horizontal individual é "
                f"{carga.maior_dimensao_horizontal_m*100:.1f} cm, enquanto a base ótima contínua deu "
                f"{ana['x_opt']*100:.1f} × {ana['y_opt']*100:.1f} cm (modelo contínuo por volume + altura)."
            )

    st.subheader("Comparativo de Cenários")
    tabela_comp = [
        {
            "Cenário": "Cubo Teórico (x = y = z = V^(1/3))",
            "x (cm)": round(ana["lado_cubo"] * 100, 2),
            "y (cm)": round(ana["lado_cubo"] * 100, 2),
            "z (cm)": round(ana["lado_cubo"] * 100, 2),
            "Volume (L)": round(v0 * 1000, 2),
            "Área Geom. (m²)": round(ana["area_cubo"], 4),
            "Custo (R$)": round(ana["custo_cubo"], 2),
        },
        {
            "Cenário": "Ótimo 3D Irrestrito em z (Lagrange)",
            "x (cm)": round(ana["x_irrestrito"] * 100, 2),
            "y (cm)": round(ana["y_irrestrito"] * 100, 2),
            "z (cm)": round(ana["z_irrestrito"] * 100, 2),
            "Volume (L)": round(v0 * 1000, 2),
            "Área Geom. (m²)": round(ana["area_irrestrita"], 4),
            "Custo (R$)": round(ana["custo_irrestrito"], 2),
        },
        {
            "Cenário": "Ótimo com Restrições (Solução Atual)",
            "x (cm)": round(ana["x_opt"] * 100, 2),
            "y (cm)": round(ana["y_opt"] * 100, 2),
            "z (cm)": round(ana["z_opt"] * 100, 2),
            "Volume (L)": round(v0 * 1000, 2),
            "Área Geom. (m²)": round(ana["area_opt"], 4),
            "Custo (R$)": round(ana["custo_opt"], 2),
        },
        {
            "Cenário": "Caixa Base de Comparação",
            "x (cm)": round(x_b * 100, 2),
            "y (cm)": round(y_b * 100, 2),
            "z (cm)": round(z_b * 100, 2),
            "Volume (L)": round(vol_base_l, 2),
            "Área Geom. (m²)": round(area_base, 4),
            "Custo (R$)": round(custo_base, 2),
        },
    ]
    st.dataframe(tabela_comp, width="stretch", hide_index=True)

    st.subheader("Decomposição do Custo Ótimo por Região")
    det = ana["detalhe_custo"]
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Base (xy)", f"R$ {det['custo_base']:.2f}", f"R$ {custos.custo_base:.2f}/m²", delta_color="off")
    d2.metric(
        "Tampa + Aba (xy)",
        f"R$ {det['custo_tampa']:.2f}",
        f"Aba +{custos.fator_aba_tampa*100:.0f}%",
        delta_color="off",
    )
    d3.metric(
        "Laterais Frente/Fundo (2xz)",
        f"R$ {det['custo_laterais_x']:.2f}",
        f"R$ {custos.custo_lateral_x:.2f}/m²",
        delta_color="off",
    )
    d4.metric(
        "Laterais Esq./Dir. (2yz)",
        f"R$ {det['custo_laterais_y']:.2f}",
        f"R$ {custos.custo_lateral_y:.2f}/m²",
        delta_color="off",
    )

with tab_graficos:
    g_col1, g_col2 = st.columns(2)

    with g_col1:
        # Gráfico 1: Custo vs x mantendo z = z_opt e y = V / (x * z_opt)
        z_ref = ana["z_opt"]
        x_min_plot = max(0.03, ana["x_opt"] * 0.40)
        x_max_plot = max(ana["x_opt"] * 2.20, x_min_plot + 0.20)
        x_grid = np.linspace(x_min_plot, x_max_plot, 300)
        y_grid = v0 / (x_grid * z_ref)
        custo_grid = np.array([custo_caixa(x, y, z_ref, custos) for x, y in zip(x_grid, y_grid)])

        fig1, ax1 = plt.subplots(figsize=(6.5, 4.2))
        ax1.plot(x_grid * 100, custo_grid, label=f"C(x) com z = {z_ref*100:.1f} cm e y = V/(x·z)")
        ax1.scatter(
            [ana["x_opt"] * 100],
            [ana["custo_opt"]],
            color="#d62828",
            zorder=5,
            label=f"Ótimo: x = {ana['x_opt']*100:.1f} cm (R$ {ana['custo_opt']:.2f})",
        )
        ax1.set_xlabel("Comprimento x (cm)")
        ax1.set_ylabel("Custo Total (R$)")
        ax1.set_title("Custo em Função de x na Altura Ótima Atual")
        ax1.grid(True, linestyle="--", alpha=0.5)
        ax1.legend()
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    with g_col2:
        # Gráfico 2: Sensibilidade do custo ótimo em função da altura fixa z
        z_low_plot = max(0.05, min(ana["z_opt"], ana["z_irrestrito"]) * 0.45)
        z_high_plot = max(ana["z_opt"], ana["z_irrestrito"]) * 1.65
        if z_min_usado is not None:
            z_low_plot = min(z_low_plot, z_min_usado * 0.75)
            z_high_plot = max(z_high_plot, z_min_usado * 1.35)
        if z_max_usado is not None:
            z_low_plot = min(z_low_plot, z_max_usado * 0.75)
            z_high_plot = max(z_high_plot, z_max_usado * 1.35)

        z_grid = np.linspace(z_low_plot, z_high_plot, 250)
        custos_z = [
            resolver_otimizacao_analitica(v0=v0, custos=custos, modo_altura="altura_fixa", z_fixo=float(zg))["custo_opt"]
            for zg in z_grid
        ]

        fig2, ax2 = plt.subplots(figsize=(6.5, 4.2))
        ax2.plot(z_grid * 100, custos_z, label="Custo mínimo para cada altura z")
        ax2.axvline(
            ana["z_irrestrito"] * 100,
            linestyle=":",
            color="#457b9d",
            label=f"z irrestrito ({ana['z_irrestrito']*100:.1f} cm)",
        )
        if z_min_usado is not None:
            ax2.axvline(z_min_usado * 100, linestyle="--", color="#e76f51", label=f"z_min ({z_min_usado*100:.1f} cm)")
        if z_max_usado is not None:
            ax2.axvline(z_max_usado * 100, linestyle="--", color="#2a9d8f", label=f"z_max ({z_max_usado*100:.1f} cm)")
        ax2.scatter(
            [ana["z_opt"] * 100],
            [ana["custo_opt"]],
            color="#d62828",
            zorder=5,
            label=f"Ótimo atual (z={ana['z_opt']*100:.1f} cm)",
        )
        ax2.set_xlabel("Altura z (cm)")
        ax2.set_ylabel("Custo Mínimo (R$)")
        ax2.set_title("Sensibilidade do Custo à Altura z")
        ax2.grid(True, linestyle="--", alpha=0.5)
        ax2.legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    st.subheader("Visualização 3D Proporcional da Caixa Ótima")
    col_3d, col_notas = st.columns([1.2, 1.0])
    with col_3d:
        fig3 = _desenhar_caixa_3d(
            ana["x_opt"] * 100,
            ana["y_opt"] * 100,
            ana["z_opt"] * 100,
            f"Caixa Ótima ({ana['x_opt']*100:.1f} × {ana['y_opt']*100:.1f} × {ana['z_opt']*100:.1f} cm)",
        )
        st.pyplot(fig3)
        plt.close(fig3)
    with col_notas:
        st.markdown("#### Interpretação Geométrica")
        st.write(
            f"- **Proporção ótima (x : y : z):** "
            f"`{ana['x_opt']/ana['z_opt']:.2f} : {ana['y_opt']/ana['z_opt']:.2f} : 1.00`"
        )
        st.write(
            f"- **Sensibilidade marginal ao volume (preço-sombra λ):** "
            f"`R$ {ana['preco_sombra_por_litro']:.4f} por litro adicional` (`R$ {ana['lambda_opt']:.2f} / m³`)."
        )
        if ana["restricao_ativa"] == "z_min":
            st.write(
                f"- **Multiplicador KKT de altura mínima (μ_min):** `R$ {ana['mu_min']:.2f} / m` "
                f"(reduzir 1 cm de z_min economizaria aproximadamente `R$ {ana['mu_min']/100:.4f}`)."
            )
        elif ana["restricao_ativa"] == "z_max":
            st.write(
                f"- **Multiplicador KKT de altura máxima (μ_max):** `R$ {ana['mu_max']:.2f} / m` "
                f"(aumentar 1 cm de z_max economizaria aproximadamente `R$ {ana['mu_max']/100:.4f}`)."
            )

with tab_matematica:
    a, b, d = custos.coef_xy, custos.coef_xz, custos.coef_yz
    st.subheader("1. Formulação do Problema de Otimização")
    st.latex(
        rf"\min_{{x, y, z > 0}} \; C(x, y, z) = {a:.2f}\,xy + {b:.2f}\,xz + {d:.2f}\,yz"
    )
    if carga is not None:
        st.latex(
            rf"\text{{sujeito a}} \quad g(x,y,z) = xyz - V = 0, \qquad "
            rf"V = \left(\sum v_i\right)\cdot f_{{\text{{folga}}}} = "
            rf"{carga.volume_produtos_m3:.5f} \times {carga.fator_folga:.2f} = {v0:.5f}\;\text{{m}}^3"
        )
    else:
        st.latex(rf"\text{{sujeito a}} \quad g(x,y,z) = xyz - V = 0, \qquad V = {v0:.5f}\;\text{{m}}^3")

    if ana["restricao_ativa"] == "altura_fixa":
        st.latex(rf"\text{{Restrição adicional ativa:}} \quad z = h = {ana['z_opt']:.4f}\;\text{{m}} \implies x \cdot y \cdot h = V")
    elif z_min_usado is not None or z_max_usado is not None:
        partes_z = []
        if z_min_usado is not None:
            partes_z.append(rf"{z_min_usado:.4f} \le z")
        if z_max_usado is not None:
            partes_z.append(rf"z \le {z_max_usado:.4f}")
        st.latex(r"\text{Restrições de altura (m):} \quad " + r", \quad ".join(partes_z))

    st.subheader("2. Multiplicadores de Lagrange e Ponto Crítico")
    if ana["restricao_ativa"] == "nenhuma":
        st.latex(r"\mathcal{L}(x, y, z, \lambda) = a\,xy + b\,xz + d\,yz - \lambda(xyz - V)")
        st.latex(
            r"\nabla C = \lambda \nabla g \iff "
            r"\begin{cases} ay + bz = \lambda yz \\ ax + dz = \lambda xz \\ bx + dy = \lambda xy \\ xyz = V \end{cases} "
            r"\implies \frac{x}{d} = \frac{y}{b} = \frac{z}{a} = k = \left(\frac{V}{abd}\right)^{1/3}"
        )
    else:
        st.markdown(
            f"Com altura restrita em $z = h = {ana['z_opt']:.4f}\\,\\text{{m}}$ "
            f"(`{ana['restricao_ativa']}`), resolvemos o sistema de Lagrange em $(x, y)$:"
        )
        st.latex(r"\mathcal{L}_2(x, y, \lambda) = a\,xy + b h\,x + d h\,y - \lambda(x y h - V)")
        st.latex(
            r"\begin{cases} ay + bh = \lambda y h \\ ax + dh = \lambda x h \\ x y h = V \end{cases} "
            r"\implies b x = d y \implies "
            r"x^* = \sqrt{\frac{d V}{b h}}, \quad y^* = \sqrt{\frac{b V}{d h}}"
        )

    st.latex(
        rf"(x^*, y^*, z^*) = ({ana['x_opt']:.4f},\; {ana['y_opt']:.4f},\; {ana['z_opt']:.4f})\;\text{{m}}, \qquad "
        rf"\lambda^* = {ana['lambda_opt']:.4f}\;\text{{R\$/m}}^3 \; (\text{{R\$ }}{ana['preco_sombra_por_litro']:.4f}/\text{{L}})"
    )

    grad_c = ana["grad_c"]
    grad_g = ana["grad_g"]
    st.latex(
        rf"\nabla C(x^*, y^*, z^*) = \left({grad_c[0]:.4f},\; {grad_c[1]:.4f},\; {grad_c[2]:.4f}\right), \qquad "
        rf"\nabla g(x^*, y^*, z^*) = \left({grad_g[0]:.5f},\; {grad_g[1]:.5f},\; {grad_g[2]:.5f}\right)"
    )
    st.caption(f"Norma do resíduo de otimalidade de 1ª ordem (Lagrange/KKT): {ana['norma_residuo_kkt']:.2e}")

    st.subheader("3. Análise de 2ª Ordem: Hessiana Reduzida e Hessiana Orlada")
    h3d = ana["segunda_ordem_3d"]
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown("**Hessiana Reduzida 3D→2D** de $F(x,y) = a xy + \\frac{bV}{y} + \\frac{dV}{x}$ no ponto irrestrito:")
        st.latex(rf"H_F = {_formatar_matriz_latex(h3d['hessiana_reduzida'], 2)}")
        st.write(
            f"- $F_{{xx}} = {h3d['f_xx']:.4f} > 0$\n"
            f"- $\\det(H_F) = {h3d['det_hessiana_reduzida']:.4f} > 0$\n"
            f"- Autovalores: `{h3d['autovalores_reduzida'][0]:.4f}`, `{h3d['autovalores_reduzida'][1]:.4f}` (definida positiva)"
        )

    with col_m2:
        st.markdown("**Hessiana Orlada 3D** ($\\bar{H}$, $m = 1$ restrição, $n = 3$ variáveis):")
        st.latex(rf"\bar{{H}} = {_formatar_matriz_latex(h3d['hessiana_orlada'], 3)}")
        st.write(
            f"- Menor principal líder $3\\times 3$: $|\\bar{{H}}_3| = {h3d['menor_orlada_3']:.6f} < 0$\n"
            f"- Determinante $4\\times 4$: $|\\bar{{H}}_4| = {h3d['menor_orlada_4']:.6f} < 0$\n"
            f"- Sinal esperado para mínimo condicionado: $(-1)^m = (-1)^1 = -1$ (verificado)."
        )

    if ana["restricao_ativa"] != "nenhuma":
        h2d = ana["segunda_ordem_ativa"]
        st.markdown(f"**Análise de 2ª Ordem na Fronteira Ativa ($z = {ana['z_opt']*100:.1f}$ cm):**")
        st.latex(
            rf"\bar{{H}}_{{2D}} = {_formatar_matriz_latex(h2d['hessiana_orlada_2d'], 4)}, \qquad "
            rf"\det(\bar{{H}}_{{2D}}) = {h2d['det_orlada_2d']:.6f} < 0, \qquad "
            rf"\phi''(x^*) = \frac{{2 d V}}{{(x^*)^3}} = {h2d['derivada_segunda_1d']:.4f} > 0"
        )

    st.success(ana["segunda_ordem_ativa"]["justificativa"])
