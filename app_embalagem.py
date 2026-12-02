"""Interface industrial (caixa/ótima) para otimização de embalagens — Cálculo II.

Arquitetura:
- ``catalogo_produtos.py`` consolida as restrições físicas do pedido (250 SKUs com nomes
  curtos, volume exigido V, altura mínima z_min e indicação de reforço estrutural).
- ``otimizacao_embalagem.py`` resolve a otimização geométrica contínua via Multiplicadores de
  Lagrange, condições KKT, análise de 2ª ordem (Hessiana Reduzida e Hessianas Orladas) e
  validação numérica independente (SLSQP).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from catalogo_produtos import (
    CATALOGO_PADRAO,
    CATALOGO_POR_ID,
    CATEGORIAS_CATALOGO,
    PERFIS_CUSTO_MERCADO,
    PRESETS_PEDIDOS,
    SELECAO_INICIAL_PADRAO,
    PerfilCustoId,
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

st.set_page_config(
    page_title="caixa/ótima — Ficha Técnica Nº 01 | Cálculo II",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ROTULO_POR_PERFIL: dict[PerfilCustoId, str] = {
    pid: perfil.rotulo_curto for pid, perfil in PERFIS_CUSTO_MERCADO.items()
}
PERFIL_POR_ROTULO: dict[str, PerfilCustoId] = {
    perfil.rotulo_curto: pid for pid, perfil in PERFIS_CUSTO_MERCADO.items()
}


def _obter_paleta(modo_escuro: bool) -> dict[str, object]:
    """Retorna os tokens de cor para Modo Claro (kraft) ou Modo Escuro técnico."""
    if modo_escuro:
        return {
            "bg": "#181614",
            "card": "#221F1C",
            "sec": "#2B2723",
            "ink": "#F2ECE1",
            "muted": "#B6ACA0",
            "border": "#3D3732",
            "border_strong": "#6E655C",
            "grid": "#342F2A",
            "tape": "#E06D36",
            "tape_hover": "#C85B26",
            "tape_fold": "#B84F1E",
            "btn_primary_text": "#181614",
            "tab_active_bg": "#F2ECE1",
            "tab_active_text": "#181614",
            "tag_bg": "#F2ECE1",
            "tag_text": "#181614",
            "reforco_bg": "#2D221B",
            "grid_sm": "rgba(242, 236, 225, 0.05)",
            "grid_lg": "rgba(242, 236, 225, 0.10)",
            "kraft_faces": ["#6A573E", "#947B59", "#816A4B", "#866E4F", "#A38863", "#B2966E"],
            "bar_colors": ["#6B6156", "#918373", "#E06D36", "#F2ECE1"],
            "input_bg": "#1D1A17",
            "chart_ref": "#A89E91",
        }
    return {
        "bg": "#F4EFE6",
        "card": "#FAF7F2",
        "sec": "#E8DEC8",
        "ink": "#26211D",
        "muted": "#5E544B",
        "border": "#26211D",
        "border_strong": "#26211D",
        "grid": "#D6CCB8",
        "tape": "#D95D24",
        "tape_hover": "#BF4E1B",
        "tape_fold": "#C4511D",
        "btn_primary_text": "#FAF7F2",
        "tab_active_bg": "#26211D",
        "tab_active_text": "#FAF7F2",
        "tag_bg": "#26211D",
        "tag_text": "#FAF7F2",
        "reforco_bg": "#F6ECE1",
        "grid_sm": "rgba(38, 33, 29, 0.065)",
        "grid_lg": "rgba(38, 33, 29, 0.12)",
        "kraft_faces": ["#AE9368", "#D6C099", "#C5AB7F", "#C7AF84", "#DFCCA8", "#E7D7B9"],
        "bar_colors": ["#A89882", "#C4B199", "#D95D24", "#26211D"],
        "input_bg": "#FAF7F2",
        "chart_ref": "#786B5E",
    }


def _injetar_estilo_ficha_tecnica(paleta: dict[str, object]) -> None:
    """Injeta tipografia (Archivo + IBM Plex Mono), paleta ativa e estética de ficha técnica."""
    st.html(
        f"""
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Archivo:wght@400;600;700;900&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">
        <style>
            :root {{
                --kraft-bg: {paleta['bg']};
                --kraft-card: {paleta['card']};
                --kraft-sec: {paleta['sec']};
                --kraft-ink: {paleta['ink']};
                --kraft-muted: {paleta['muted']};
                --kraft-border: {paleta['border']};
                --kraft-tape: {paleta['tape']};
                --kraft-input: {paleta['input_bg']};
            }}

            html, body, [data-testid="stAppViewContainer"], .stApp {{
                background-color: var(--kraft-bg) !important;
                color: var(--kraft-ink) !important;
                font-family: "Archivo", sans-serif !important;
            }}

            [data-testid="stHeader"] {{
                background-color: var(--kraft-bg) !important;
                border-bottom: 1px solid var(--kraft-border) !important;
            }}

            .block-container {{
                padding-top: 1.8rem !important;
                padding-bottom: 2.8rem !important;
                max-width: 1380px !important;
            }}

            h1, h2, h3, h4, p, li, span, label {{
                color: var(--kraft-ink);
            }}
            h1, h2, h3, h4 {{
                font-family: "Archivo", sans-serif !important;
                letter-spacing: -0.025em !important;
            }}

            code, pre {{
                font-family: "IBM Plex Mono", monospace !important;
                background-color: var(--kraft-sec) !important;
                color: var(--kraft-ink) !important;
                border-radius: 2px !important;
            }}

            .katex, .katex * {{
                color: var(--kraft-ink) !important;
            }}

            /* Cantos retos e bordas sólidas finas */
            [data-testid="stVerticalBlockBorderWrapper"],
            .stButton > button,
            .stTextInput input,
            .stNumberInput input,
            .stSelectbox > div > div,
            [data-testid="stDataFrame"],
            [data-testid="stAlert"],
            [data-testid="stExpander"],
            [data-baseweb="select"] > div,
            [data-baseweb="input"] > div {{
                border-radius: 2px !important;
                box-shadow: none !important;
            }}

            [data-testid="stVerticalBlockBorderWrapper"] {{
                background-color: var(--kraft-card) !important;
                border: 1px solid var(--kraft-border) !important;
            }}

            /* Inputs, selects e expanders sincronizados com o tema */
            .stTextInput input,
            .stNumberInput input,
            [data-baseweb="select"] > div,
            [data-baseweb="input"] > div {{
                background-color: var(--kraft-input) !important;
                color: var(--kraft-ink) !important;
                border-color: var(--kraft-border) !important;
            }}
            [data-baseweb="popover"] ul,
            [data-baseweb="popover"] li,
            [role="listbox"],
            [role="option"] {{
                background-color: var(--kraft-card) !important;
                color: var(--kraft-ink) !important;
            }}
            [role="option"]:hover {{
                background-color: var(--kraft-sec) !important;
            }}

            [data-testid="stExpander"] {{
                background-color: var(--kraft-card) !important;
                border: 1px solid var(--kraft-border) !important;
            }}
            [data-testid="stExpander"] summary,
            [data-testid="stExpander"] summary p {{
                font-family: "IBM Plex Mono", monospace !important;
                font-size: 0.76rem !important;
                text-transform: uppercase !important;
                letter-spacing: 0.05em !important;
                color: var(--kraft-ink) !important;
            }}

            /* Segmented control técnico */
            [data-testid="stSegmentedControl"] button {{
                border-radius: 2px !important;
                border-color: var(--kraft-border) !important;
                font-family: "IBM Plex Mono", monospace !important;
                font-size: 0.74rem !important;
            }}

            /* Botões técnicos */
            .stButton > button {{
                background-color: var(--kraft-card) !important;
                color: var(--kraft-ink) !important;
                border: 1px solid var(--kraft-border) !important;
                font-family: "IBM Plex Mono", monospace !important;
                font-size: 0.75rem !important;
                text-transform: uppercase !important;
                letter-spacing: 0.04em !important;
                font-weight: 500 !important;
                padding: 0.42rem 0.7rem !important;
                transition: background-color 0.12s ease, color 0.12s ease;
            }}
            .stButton > button:hover {{
                background-color: var(--kraft-sec) !important;
                border-color: var(--kraft-ink) !important;
                color: var(--kraft-ink) !important;
            }}
            .stButton > button[kind="primary"] {{
                background-color: var(--kraft-tape) !important;
                color: {paleta['btn_primary_text']} !important;
                border: 1px solid var(--kraft-border) !important;
                font-weight: 600 !important;
            }}
            .stButton > button[kind="primary"]:hover {{
                background-color: {paleta['tape_hover']} !important;
                color: {paleta['btn_primary_text']} !important;
            }}

            /* Rótulos dos widgets em IBM Plex Mono caixa-alta */
            .stTextInput label p,
            .stNumberInput label p,
            .stSelectbox label p,
            .stSlider label p,
            .stCheckbox label p,
            .stRadio label p,
            [data-testid="stWidgetLabel"] p {{
                font-family: "IBM Plex Mono", monospace !important;
                font-size: 0.73rem !important;
                text-transform: uppercase !important;
                letter-spacing: 0.05em !important;
                color: var(--kraft-ink) !important;
                font-weight: 500 !important;
            }}

            [data-testid="stCaptionContainer"] p {{
                color: var(--kraft-muted) !important;
                font-family: "IBM Plex Mono", monospace !important;
                font-size: 0.74rem !important;
            }}

            /* Abas estilo fichário industrial */
            .stTabs [data-baseweb="tab-list"] {{
                gap: 0px !important;
                border-bottom: 2px solid var(--kraft-border) !important;
                background-color: transparent !important;
                margin-bottom: 1.15rem !important;
            }}
            .stTabs [data-baseweb="tab"] {{
                font-family: "IBM Plex Mono", monospace !important;
                font-size: 0.78rem !important;
                text-transform: uppercase !important;
                letter-spacing: 0.06em !important;
                font-weight: 600 !important;
                color: var(--kraft-muted) !important;
                background-color: var(--kraft-sec) !important;
                border: 1px solid var(--kraft-border) !important;
                border-bottom: none !important;
                border-radius: 2px 2px 0 0 !important;
                padding: 0.6rem 1.2rem !important;
                margin-right: 4px !important;
            }}
            .stTabs [aria-selected="true"] {{
                background-color: {paleta['tab_active_bg']} !important;
                color: {paleta['tab_active_text']} !important;
            }}
            .stTabs [aria-selected="true"] p {{
                color: {paleta['tab_active_text']} !important;
            }}
            .stTabs [data-baseweb="tab-highlight"] {{
                background-color: var(--kraft-tape) !important;
                height: 3px !important;
            }}

            /* Cabeçalho ficha técnica */
            .spec-header {{
                background-color: var(--kraft-card);
                border: 1px solid var(--kraft-border);
                border-top: 4px solid var(--kraft-ink);
                border-radius: 2px;
                padding: 1.05rem 1.35rem;
                margin-bottom: 1rem;
                display: flex;
                flex-wrap: wrap;
                justify-content: space-between;
                align-items: flex-end;
                gap: 0.9rem;
            }}
            .spec-overtitle {{
                font-family: "IBM Plex Mono", monospace;
                font-size: 0.72rem;
                letter-spacing: 0.11em;
                text-transform: uppercase;
                color: var(--kraft-muted);
                margin-bottom: 0.2rem;
            }}
            .spec-title {{
                font-family: "Archivo", sans-serif;
                font-weight: 900;
                font-size: 2.45rem;
                line-height: 0.96;
                letter-spacing: -0.04em;
                color: var(--kraft-ink);
                margin: 0;
            }}
            .spec-title .slash {{
                color: var(--kraft-tape);
            }}
            .spec-meta {{
                font-family: "IBM Plex Mono", monospace;
                font-size: 0.72rem;
                color: var(--kraft-ink);
                background-color: var(--kraft-sec);
                border: 1px solid var(--kraft-border);
                border-radius: 2px;
                padding: 0.5rem 0.8rem;
                line-height: 1.48;
                max-width: 470px;
            }}

            /* Títulos de seção técnicos */
            .sec-tag {{
                font-family: "IBM Plex Mono", monospace;
                font-size: 0.70rem;
                text-transform: uppercase;
                letter-spacing: 0.09em;
                color: {paleta['tag_text']};
                background-color: {paleta['tag_bg']};
                display: inline-block;
                padding: 0.16rem 0.55rem;
                border-radius: 2px;
                margin-bottom: 0.55rem;
            }}
            .sec-tag.accent {{
                background-color: var(--kraft-tape);
                color: {paleta['btn_primary_text']};
            }}

            /* Linhas do carrinho de pedido */
            .cart-header {{
                font-family: "IBM Plex Mono", monospace;
                font-size: 0.68rem;
                text-transform: uppercase;
                letter-spacing: 0.07em;
                color: var(--kraft-muted);
                border-bottom: 1px solid var(--kraft-border);
                padding-bottom: 0.25rem;
                margin-top: 0.35rem;
                margin-bottom: 0.3rem;
            }}
            .cart-item-name {{
                font-family: "Archivo", sans-serif;
                font-weight: 700;
                font-size: 0.88rem;
                color: var(--kraft-ink);
                line-height: 1.25;
            }}
            .cart-item-meta {{
                font-family: "IBM Plex Mono", monospace;
                font-size: 0.69rem;
                color: var(--kraft-muted);
                margin-top: 0.12rem;
            }}
            .cart-item-meta .flag {{
                color: var(--kraft-tape);
                font-weight: 600;
            }}
            .cart-sub {{
                font-family: "IBM Plex Mono", monospace;
                font-size: 0.82rem;
                font-weight: 600;
                color: var(--kraft-ink);
                text-align: right;
                padding-top: 0.35rem;
            }}
            .cart-sep {{
                border-bottom: 1px dashed var(--kraft-border);
                opacity: 0.45;
                margin: 0.22rem 0 0.32rem 0;
            }}

            /* Grade milimetrada para área de cálculo e desenho 3D */
            .st-key-painel_milimetrado {{
                background-color: var(--kraft-card) !important;
                background-image:
                    linear-gradient(to right, {paleta['grid_sm']} 1px, transparent 1px),
                    linear-gradient(to bottom, {paleta['grid_sm']} 1px, transparent 1px),
                    linear-gradient(to right, {paleta['grid_lg']} 1px, transparent 1px),
                    linear-gradient(to bottom, {paleta['grid_lg']} 1px, transparent 1px) !important;
                background-size: 16px 16px, 16px 16px, 80px 80px, 80px 80px !important;
                border: 1px solid var(--kraft-border) !important;
                border-radius: 2px !important;
                padding: 1rem 1.15rem !important;
            }}

            /* Grade de KPIs — números sem quebra feia em várias linhas */
            .kpi-grid {{
                display: grid;
                grid-template-columns: 1.48fr 0.92fr 0.96fr 1.04fr;
                gap: 0.55rem;
                margin-bottom: 0.8rem;
            }}
            @media (max-width: 1120px) {{
                .kpi-grid {{
                    grid-template-columns: repeat(2, minmax(0, 1fr));
                }}
            }}
            .kpi-cell {{
                background-color: var(--kraft-card);
                border: 1px solid var(--kraft-border);
                border-radius: 2px;
                padding: 0.65rem 0.72rem;
                min-width: 0;
            }}
            .kpi-cell.highlight {{
                background-color: var(--kraft-sec);
                border-left: 4px solid var(--kraft-tape);
            }}
            .kpi-label {{
                font-family: "IBM Plex Mono", monospace;
                font-size: 0.65rem;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: var(--kraft-muted);
                margin-bottom: 0.24rem;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }}
            .kpi-val {{
                font-family: "IBM Plex Mono", monospace;
                font-size: clamp(0.86rem, 1.02vw, 1.06rem);
                font-weight: 600;
                color: var(--kraft-ink);
                line-height: 1.25;
                white-space: nowrap;
            }}
            .kpi-val.orange {{
                color: var(--kraft-tape);
            }}
            .kpi-sub {{
                font-family: "IBM Plex Mono", monospace;
                font-size: 0.69rem;
                color: var(--kraft-muted);
                margin-top: 0.22rem;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }}
            .kpi-strike {{
                text-decoration: line-through;
                color: var(--kraft-muted);
                margin-right: 0.3rem;
            }}

            /* Explicação prática limpa */
            .explain-strip {{
                background-color: var(--kraft-sec);
                border: 1px solid var(--kraft-border);
                border-left: 4px solid var(--kraft-tape);
                border-radius: 2px;
                padding: 0.62rem 0.85rem;
                font-family: "Archivo", sans-serif;
                font-size: 0.86rem;
                color: var(--kraft-ink);
                margin-bottom: 0.8rem;
                line-height: 1.45;
            }}
            .explain-strip .explain-foot {{
                font-family: "IBM Plex Mono", monospace;
                font-size: 0.70rem;
                color: var(--kraft-muted);
                margin-top: 0.3rem;
            }}

            /* Nota curta de sugestão de reforço (1 linha) */
            .hint-line {{
                background-color: {paleta['reforco_bg']};
                border: 1px solid var(--kraft-border);
                border-left: 3px solid var(--kraft-tape);
                border-radius: 2px;
                padding: 0.42rem 0.68rem;
                font-family: "IBM Plex Mono", monospace;
                font-size: 0.73rem;
                color: var(--kraft-ink);
                margin-top: 0.35rem;
                margin-bottom: 0.55rem;
            }}

            /* Faixa de impacto por lote */
            .lot-strip {{
                display: grid;
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: 0.55rem;
                margin-top: 0.65rem;
            }}
            @media (max-width: 820px) {{
                .lot-strip {{
                    grid-template-columns: 1fr;
                }}
            }}
            .lot-box {{
                background-color: var(--kraft-card);
                border: 1px solid var(--kraft-border);
                border-radius: 2px;
                padding: 0.58rem 0.72rem;
                font-family: "IBM Plex Mono", monospace;
            }}
            .lot-box .lot-title {{
                font-size: 0.66rem;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: var(--kraft-muted);
            }}
            .lot-box .lot-num {{
                font-size: 0.94rem;
                font-weight: 600;
                color: var(--kraft-ink);
                margin-top: 0.14rem;
                white-space: nowrap;
            }}
            .lot-box .lot-save {{
                font-size: 0.71rem;
                color: var(--kraft-tape);
                font-weight: 600;
                margin-top: 0.12rem;
                white-space: nowrap;
            }}

            /* Veredito matemático */
            .verdict-box {{
                background-color: var(--kraft-sec);
                border: 1px solid var(--kraft-border);
                border-left: 5px solid var(--kraft-tape);
                border-radius: 2px;
                padding: 0.72rem 0.95rem;
                font-family: "IBM Plex Mono", monospace;
                font-size: 0.79rem;
                color: var(--kraft-ink);
                margin-top: 0.6rem;
            }}

            /* Tabelas HTML estilizadas para respeitar Modo Claro e Modo Escuro */
            table.spec-table {{
                width: 100%;
                border-collapse: collapse;
                font-family: "IBM Plex Mono", monospace;
                font-size: 0.76rem;
                background-color: var(--kraft-card);
                color: var(--kraft-ink);
                border: 1px solid var(--kraft-border);
            }}
            table.spec-table th {{
                background-color: var(--kraft-sec);
                color: var(--kraft-ink);
                text-align: left;
                padding: 0.55rem 0.65rem;
                border-bottom: 2px solid var(--kraft-border);
                border-right: 1px solid var(--kraft-border);
                text-transform: uppercase;
                font-size: 0.69rem;
                letter-spacing: 0.05em;
            }}
            table.spec-table td {{
                padding: 0.5rem 0.65rem;
                border-bottom: 1px solid var(--kraft-border);
                border-right: 1px solid var(--kraft-border);
                color: var(--kraft-ink);
            }}
            table.spec-table tr.row-opt td {{
                background-color: {paleta['reforco_bg']};
                font-weight: 600;
            }}
            table.spec-table .num {{
                text-align: right;
                white-space: nowrap;
            }}
        </style>
        """
    )


def _fmt_num(valor: float, casas: int = 1) -> str:
    txt = f"{valor:,.{casas}f}"
    return txt.replace(",", "_").replace(".", ",").replace("_", ".")


def _formatar_reais(valor: float, casas: int = 2) -> str:
    return f"R$ {_fmt_num(valor, casas)}"


def _formatar_matriz_latex(matriz: np.ndarray, casas: int = 4) -> str:
    linhas = []
    for row in matriz:
        termos = [f"{val:.{casas}f}" for val in row]
        linhas.append(" & ".join(termos))
    return r"\begin{bmatrix}" + r" \\ ".join(linhas) + r"\end{bmatrix}"


def _caixa_convencional(v0: float, z_ref: float, razao_xy: float = 1.5) -> tuple[float, float, float]:
    """Gera uma caixa convencional de mercado com o mesmo volume V e base x = razao_xy * y."""
    z_b = max(0.05, z_ref)
    y_b = float(np.sqrt(v0 / (razao_xy * z_b)))
    x_b = razao_xy * y_b
    return x_b, y_b, z_b


def _explicar_resultado_pratico(
    ana: dict,
    custos: ParametrosCusto,
    carga: RestricoesCatalogo | None,
) -> str:
    """Traduz o regime matemático ótimo para uma explicação direta e clara para o usuário."""
    z_cm = ana["z_opt"] * 100.0
    x_cm = ana["x_opt"] * 100.0
    y_cm = ana["y_opt"] * 100.0
    restr = ana["restricao_ativa"]

    if restr == "z_min":
        if carga is not None and carga.item_mais_alto is not None:
            return (
                f"Altura guiada pelo maior item do pedido ({carga.item_mais_alto.nome}, "
                f"{_fmt_num(z_cm)} cm): a base ficou em {_fmt_num(x_cm)} × {_fmt_num(y_cm)} cm "
                "para acomodar o volume com o menor gasto de papelão."
            )
        return (
            f"Altura travada no limite mínimo ({_fmt_num(z_cm)} cm): a base se ajustou para "
            f"{_fmt_num(x_cm)} × {_fmt_num(y_cm)} cm minimizando a área total de material."
        )

    if restr == "z_max":
        return (
            f"Altura travada no limite máximo da prateleira ({_fmt_num(z_cm)} cm): a base se alargou "
            f"para {_fmt_num(x_cm)} × {_fmt_num(y_cm)} cm para manter o volume com o menor gasto de papelão."
        )

    if restr == "altura_fixa":
        return (
            f"Altura fixada em {_fmt_num(z_cm)} cm: o comprimento ({_fmt_num(x_cm)} cm) e a largura "
            f"({_fmt_num(y_cm)} cm) foram otimizados para entregar o volume exigido gastando o mínimo de papelão."
        )

    if custos.eh_uniforme:
        return (
            f"Altura livre: como todas as faces têm o mesmo preço por m², o formato cúbico "
            f"({_fmt_num(z_cm)} cm de lado) é o que gasta menos papelão para este volume."
        )

    if custos.coef_xy > max(custos.coef_xz, custos.coef_yz) + 1e-6:
        return (
            f"Altura livre: a caixa ficou mais alta ({_fmt_num(z_cm)} cm) porque o fundo reforçado "
            "e a tampa com aba custam mais caro por m² do que as laterais."
        )

    return (
        f"Altura livre: as dimensões ({_fmt_num(x_cm)} × {_fmt_num(y_cm)} × {_fmt_num(z_cm)} cm) "
        "equilibram as diferenças de preço por m² entre base, tampa e laterais."
    )


def _aplicar_estilo_eixo(ax: plt.Axes, paleta: dict[str, object]) -> None:
    """Aplica paleta ativa (claro kraft ou escuro técnico) nos eixos do Matplotlib."""
    ink = str(paleta["ink"])
    ax.set_facecolor(str(paleta["card"]))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(ink)
    ax.spines["bottom"].set_color(ink)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(colors=ink, labelsize=8.5)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily("monospace")
    ax.grid(True, linestyle="--", linewidth=0.7, color=str(paleta["grid"]), alpha=0.95)


def _desenhar_caixa_isometrica_3d(
    x_cm: float,
    y_cm: float,
    z_cm: float,
    subtitulo: str,
    paleta: dict[str, object],
) -> plt.Figure:
    """Desenha projeção isométrica/3D proporcional da caixa kraft com fita laranja na tampa e cotas."""
    ink = str(paleta["ink"])
    tape = str(paleta["tape"])
    tape_fold = str(paleta["tape_fold"])
    cores_kraft = list(paleta["kraft_faces"])  # type: ignore[arg-type]

    fig = plt.figure(figsize=(6.4, 4.7), dpi=140)
    fig.patch.set_alpha(0.0)
    ax = fig.add_subplot(111, projection="3d")
    ax.patch.set_alpha(0.0)

    v = np.array(
        [
            [0.0, 0.0, 0.0],
            [x_cm, 0.0, 0.0],
            [x_cm, y_cm, 0.0],
            [0.0, y_cm, 0.0],
            [0.0, 0.0, z_cm],
            [x_cm, 0.0, z_cm],
            [x_cm, y_cm, z_cm],
            [0.0, y_cm, z_cm],
        ],
        dtype=float,
    )
    faces_caixa = [
        [v[0], v[1], v[2], v[3]],
        [v[0], v[1], v[5], v[4]],
        [v[2], v[3], v[7], v[6]],
        [v[1], v[2], v[6], v[5]],
        [v[0], v[3], v[7], v[4]],
        [v[4], v[5], v[6], v[7]],
    ]
    edge_col = "#181614" if paleta["bg"] == "#181614" else ink
    caixa_poly = Poly3DCollection(
        faces_caixa,
        facecolors=cores_kraft,
        linewidths=1.35,
        edgecolors=edge_col,
        alpha=0.96,
    )
    ax.add_collection3d(caixa_poly)

    # Faixa de fita adesiva laranja centralizada na tampa + dobras laterais curtas
    largura_fita = max(min(y_cm * 0.17, 5.2), y_cm * 0.11)
    y0_f = (y_cm - largura_fita) / 2.0
    y1_f = (y_cm + largura_fita) / 2.0
    eps = max(x_cm, y_cm, z_cm) * 0.004
    dobra_z = max(z_cm * 0.14, 1.2)
    z_dobra = max(0.0, z_cm - dobra_z)

    faces_fita = [
        [
            [0.0, y0_f, z_cm + eps],
            [x_cm, y0_f, z_cm + eps],
            [x_cm, y1_f, z_cm + eps],
            [0.0, y1_f, z_cm + eps],
        ],
        [
            [x_cm + eps, y0_f, z_dobra],
            [x_cm + eps, y1_f, z_dobra],
            [x_cm + eps, y1_f, z_cm + eps],
            [x_cm + eps, y0_f, z_cm + eps],
        ],
        [
            [-eps, y0_f, z_dobra],
            [-eps, y1_f, z_dobra],
            [-eps, y1_f, z_cm + eps],
            [-eps, y0_f, z_cm + eps],
        ],
    ]
    fita_poly = Poly3DCollection(
        faces_fita,
        facecolors=[tape, tape_fold, tape_fold],
        linewidths=0.9,
        edgecolors=edge_col,
        alpha=0.98,
    )
    ax.add_collection3d(fita_poly)
    ax.plot(
        [0.0, x_cm],
        [y_cm / 2.0, y_cm / 2.0],
        [z_cm + eps * 1.4, z_cm + eps * 1.4],
        color=edge_col,
        lw=0.7,
        ls=":",
    )

    limite = max(x_cm, y_cm, z_cm) * 1.22
    off = limite * 0.075

    # Cota X
    ax.plot([0.0, x_cm], [-off, -off], [0.0, 0.0], color=ink, lw=1.0)
    ax.plot([0.0, 0.0], [0.0, -off * 1.15], [0.0, 0.0], color=ink, lw=0.7, ls="--")
    ax.plot([x_cm, x_cm], [0.0, -off * 1.15], [0.0, 0.0], color=ink, lw=0.7, ls="--")
    ax.text(
        x_cm / 2.0,
        -off * 1.68,
        0.0,
        f"x = {_fmt_num(x_cm)} cm",
        color=ink,
        fontsize=8.8,
        fontfamily="monospace",
        fontweight="bold",
        ha="center",
        va="center",
    )

    # Cota Y
    ax.plot([x_cm + off, x_cm + off], [0.0, y_cm], [0.0, 0.0], color=ink, lw=1.0)
    ax.plot([x_cm, x_cm + off * 1.15], [0.0, 0.0], [0.0, 0.0], color=ink, lw=0.7, ls="--")
    ax.plot([x_cm, x_cm + off * 1.15], [y_cm, y_cm], [0.0, 0.0], color=ink, lw=0.7, ls="--")
    ax.text(
        x_cm + off * 1.88,
        y_cm / 2.0,
        0.0,
        f"y = {_fmt_num(y_cm)} cm",
        color=ink,
        fontsize=8.8,
        fontfamily="monospace",
        fontweight="bold",
        ha="center",
        va="center",
    )

    # Cota Z
    ax.plot([x_cm + off, x_cm + off], [y_cm, y_cm], [0.0, z_cm], color=tape, lw=1.2)
    ax.plot([x_cm, x_cm + off * 1.15], [y_cm, y_cm], [z_cm, z_cm], color=tape, lw=0.75, ls="--")
    ax.text(
        x_cm + off * 1.88,
        y_cm,
        z_cm / 2.0,
        f"z = {_fmt_num(z_cm)} cm",
        color=tape,
        fontsize=8.8,
        fontfamily="monospace",
        fontweight="bold",
        ha="left",
        va="center",
    )

    ax.set_xlim(-off * 1.5, limite)
    ax.set_ylim(-off * 2.2, limite)
    ax.set_zlim(0.0, limite * 0.96)
    ax.set_box_aspect((1.0, 1.0, 0.88))
    ax.view_init(elev=23, azim=-40)
    ax.set_axis_off()
    ax.set_title(subtitulo, fontsize=9.0, fontfamily="monospace", fontweight="bold", color=ink, pad=2)
    plt.tight_layout(pad=0.2)
    return fig


def _renderizar_tabela_html(colunas: list[str], linhas: list[list[str]], idx_destaque: int | None = None) -> None:
    """Renderiza tabela técnica HTML que acompanha perfeitamente Modo Claro e Modo Escuro."""
    ths = "".join(f"<th>{c}</th>" for c in colunas)
    trs: list[str] = []
    for i, linha in enumerate(linhas):
        cls = ' class="row-opt"' if idx_destaque is not None and i == idx_destaque else ""
        tds = "".join(
            f'<td class="{"num" if j > 0 else ""}">{cel}</td>' for j, cel in enumerate(linha)
        )
        trs.append(f"<tr{cls}>{tds}</tr>")
    st.html(
        f"""
        <div style="overflow-x:auto;">
            <table class="spec-table">
                <thead><tr>{ths}</tr></thead>
                <tbody>{"".join(trs)}</tbody>
            </table>
        </div>
        """
    )


def _inicializar_estado() -> None:
    if "tema_ui" not in st.session_state:
        st.session_state["tema_ui"] = "Modo Claro"
    if "pedido" not in st.session_state:
        st.session_state["pedido"] = dict(SELECAO_INICIAL_PADRAO)
    if "preset_ativo" not in st.session_state:
        st.session_state["preset_ativo"] = "Pedido Misto Multiutilidades"
    if "tipo_papelao" not in st.session_state:
        carga_ini = calcular_restricoes_catalogo(st.session_state["pedido"])
        st.session_state["tipo_papelao"] = ROTULO_POR_PERFIL[carga_ini.perfil_custo_recomendado]


def _carregar_preset(nome_preset: str) -> None:
    novo_pedido = dict(PRESETS_PEDIDOS[nome_preset])
    st.session_state["pedido"] = novo_pedido
    st.session_state["preset_ativo"] = nome_preset
    carga_nova = calcular_restricoes_catalogo(novo_pedido)
    st.session_state["tipo_papelao"] = ROTULO_POR_PERFIL[carga_nova.perfil_custo_recomendado]
    for pid, qtd in novo_pedido.items():
        st.session_state[f"qtd_item_{pid}"] = int(qtd)


def _limpar_pedido() -> None:
    st.session_state["pedido"] = {}
    st.session_state["preset_ativo"] = "Personalizado"


def _adicionar_item_ao_pedido(sku_id: str, qtd: int) -> None:
    pedido: dict[str, int] = dict(st.session_state["pedido"])
    nova_qtd = min(100, int(pedido.get(sku_id, 0)) + int(qtd))
    if nova_qtd > 0:
        pedido[sku_id] = nova_qtd
        st.session_state[f"qtd_item_{sku_id}"] = nova_qtd
    st.session_state["pedido"] = pedido
    st.session_state["preset_ativo"] = "Personalizado"


def _atualizar_qtd_item(sku_id: str) -> None:
    chave = f"qtd_item_{sku_id}"
    if chave not in st.session_state:
        return
    nova_qtd = int(st.session_state[chave])
    pedido: dict[str, int] = dict(st.session_state["pedido"])
    if nova_qtd <= 0:
        pedido.pop(sku_id, None)
    else:
        pedido[sku_id] = min(100, nova_qtd)
    st.session_state["pedido"] = pedido
    st.session_state["preset_ativo"] = "Personalizado"


def _remover_item_do_pedido(sku_id: str) -> None:
    pedido: dict[str, int] = dict(st.session_state["pedido"])
    pedido.pop(sku_id, None)
    st.session_state["pedido"] = pedido
    st.session_state.pop(f"qtd_item_{sku_id}", None)
    st.session_state["preset_ativo"] = "Personalizado"


# ---------------------------------------------------------------------------
# Inicialização, Alternador Modo Claro / Modo Escuro e Cabeçalho
# ---------------------------------------------------------------------------
_inicializar_estado()

top_spacer, top_theme = st.columns([4.2, 1.3], vertical_alignment="center")
with top_spacer:
    st.caption("FICHA TÉCNICA Nº 01 — OTIMIZAÇÃO DE EMBALAGENS | CÁLCULO II")
with top_theme:
    tema_escolhido = st.segmented_control(
        "Tema visual",
        options=["Modo Claro", "Modo Escuro"],
        key="tema_ui",
        label_visibility="collapsed",
    )
    if tema_escolhido is None:
        tema_escolhido = "Modo Claro"

modo_escuro = tema_escolhido == "Modo Escuro"
paleta = _obter_paleta(modo_escuro)
_injetar_estilo_ficha_tecnica(paleta)

st.html(
    """
    <div class="spec-header">
        <div>
            <div class="spec-overtitle">FICHA TÉCNICA Nº 01 &mdash; OTIMIZAÇÃO DE EMBALAGENS | CÁLCULO II</div>
            <h1 class="spec-title">caixa<span class="slash">/</span>ótima</h1>
        </div>
        <div class="spec-meta">
            <strong>ARQUITETURA:</strong> O catálogo de 250 SKUs define volume (V), altura mínima (z_min)
            e indicação de reforço. O núcleo de Cálculo II calcula a caixa de menor custo via Lagrange,
            KKT, Hessianas e validação cruzada SLSQP.
        </div>
    </div>
    """
)

# ---------------------------------------------------------------------------
# Navegação em 3 Abas Limpas
# ---------------------------------------------------------------------------
tab_pedido, tab_sensibilidade, tab_prova = st.tabs(
    [
        "01 / PEDIDO & OTIMIZAÇÃO",
        "02 / SENSIBILIDADE & COMPARATIVO",
        "03 / PROVA MATEMÁTICA (CÁLCULO II)",
    ]
)

# ---------------------------------------------------------------------------
# ABA 1 — PEDIDO & OTIMIZAÇÃO
# ---------------------------------------------------------------------------
with tab_pedido:
    col_ctrl, col_calc = st.columns([1.02, 1.18], gap="large")

    with col_ctrl:
        # BLOCO 01: CATÁLOGO DE 250 ITENS E CARRINHO COM EDIÇÃO POR LINHA
        with st.container(border=True):
            st.html('<span class="sec-tag">01 // MONTAGEM DO PEDIDO (250 PRODUTOS)</span>')
            origem_carga = st.segmented_control(
                "Origem da carga",
                options=["Catálogo Multiutilidades (250 SKUs)", "Volume Manual (Clássico)"],
                default="Catálogo Multiutilidades (250 SKUs)",
                key="origem_carga",
            )
            if origem_carga is None:
                origem_carga = "Catálogo Multiutilidades (250 SKUs)"

            carga: RestricoesCatalogo | None = None
            z_min_catalogo: float | None = None

            if origem_carga == "Catálogo Multiutilidades (250 SKUs)":
                st.caption(f"Presets de pedido (ativo: {st.session_state['preset_ativo']})")
                preset_nomes = list(PRESETS_PEDIDOS.keys())
                p_row1 = st.columns(2, gap="small")
                p_row1[0].button(
                    preset_nomes[0],
                    width="stretch",
                    key="btn_preset_0",
                    on_click=_carregar_preset,
                    args=(preset_nomes[0],),
                )
                p_row1[1].button(
                    preset_nomes[1],
                    width="stretch",
                    key="btn_preset_1",
                    on_click=_carregar_preset,
                    args=(preset_nomes[1],),
                )
                p_row2 = st.columns(2, gap="small")
                p_row2[0].button(
                    preset_nomes[2],
                    width="stretch",
                    key="btn_preset_2",
                    on_click=_carregar_preset,
                    args=(preset_nomes[2],),
                )
                p_row2[1].button(
                    preset_nomes[3],
                    width="stretch",
                    key="btn_preset_3",
                    on_click=_carregar_preset,
                    args=(preset_nomes[3],),
                )

                st.divider()
                f_col1, f_col2 = st.columns([1.15, 1.0], gap="small")
                termo_busca = f_col1.text_input(
                    "Buscar produto ou código SKU",
                    placeholder="Ex.: garrafa, tinta, resma, ventilador",
                    key="busca_catalogo",
                )
                cat_filtro = f_col2.selectbox(
                    "Categoria",
                    options=["Todas as categorias", *CATEGORIAS_CATALOGO],
                    index=0,
                    key="filtro_categoria",
                )

                chk_col1, chk_col2 = st.columns(2, gap="small")
                so_fragil = chk_col1.checkbox("Somente frágeis / pesados", value=False, key="flt_fragil")
                so_em_pe = chk_col2.checkbox("Somente posição vertical", value=False, key="flt_em_pe")

                termo_norm = termo_busca.strip().lower()
                produtos_filtrados = [
                    p
                    for p in CATALOGO_PADRAO
                    if (cat_filtro == "Todas as categorias" or p.categoria == cat_filtro)
                    and (not so_fragil or p.fragil_ou_pesado)
                    and (not so_em_pe or p.exige_em_pe)
                    and (not termo_norm or termo_norm in p.nome.lower() or termo_norm in p.id.lower())
                ]
                st.caption(f"{len(produtos_filtrados)} de {len(CATALOGO_PADRAO)} produtos disponíveis neste filtro.")

                # Seletor de produto em largura total (linha própria) acima de quantidade e botão adicionar
                if produtos_filtrados:
                    sku_escolhido = st.selectbox(
                        "Produto para adicionar ao pedido",
                        options=[p.id for p in produtos_filtrados],
                        format_func=lambda pid: (
                            f"{CATALOGO_POR_ID[pid].nome} "
                            f"({_fmt_num(CATALOGO_POR_ID[pid].comprimento_cm)} × "
                            f"{_fmt_num(CATALOGO_POR_ID[pid].largura_cm)} × "
                            f"{_fmt_num(CATALOGO_POR_ID[pid].altura_cm)} cm | "
                            f"{_fmt_num(CATALOGO_POR_ID[pid].volume_litros, 2)} L)"
                        ),
                        key="sku_selecionado_add",
                    )
                    add_c1, add_c2 = st.columns([1.0, 1.6], gap="small", vertical_alignment="bottom")
                    qtd_add = add_c1.number_input(
                        "Quantidade (1 a 100)",
                        min_value=1,
                        max_value=100,
                        value=1,
                        step=1,
                        key="qtd_para_add",
                    )
                    add_c2.button(
                        "Adicionar ao pedido",
                        type="primary",
                        width="stretch",
                        key="btn_adicionar_sku",
                        on_click=_adicionar_item_ao_pedido,
                        args=(sku_escolhido, int(qtd_add)),
                    )
                else:
                    st.warning("Nenhum produto encontrado para o filtro atual.")

                # Lista interativa de itens do pedido (edição de quantidade e remoção individual por linha)
                pedido_atual: dict[str, int] = st.session_state["pedido"]
                if pedido_atual:
                    st.html(
                        f'<div class="cart-header">ITENS NO PEDIDO ({len(pedido_atual)} SKUS | '
                        f'{sum(pedido_atual.values())} UNIDADES)</div>'
                    )
                    for pid, qtd in list(pedido_atual.items()):
                        prod = CATALOGO_POR_ID[pid]
                        if f"qtd_item_{pid}" not in st.session_state:
                            st.session_state[f"qtd_item_{pid}"] = int(qtd)

                        tags_html: list[str] = []
                        if prod.fragil_ou_pesado:
                            tags_html.append('<span class="flag">FRÁGIL/PESADO</span>')
                        if prod.exige_em_pe:
                            tags_html.append('<span class="flag">EM PÉ</span>')
                        tags_sep = f" &middot; {' &middot; '.join(tags_html)}" if tags_html else ""

                        rc1, rc2, rc3, rc4 = st.columns(
                            [2.65, 1.05, 0.80, 0.95],
                            gap="small",
                            vertical_alignment="center",
                        )
                        rc1.html(
                            f"""
                            <div class="cart-item-name">{prod.nome}</div>
                            <div class="cart-item-meta">
                                {prod.id} &middot; {_fmt_num(prod.comprimento_cm)}&times;{_fmt_num(prod.largura_cm)}&times;{_fmt_num(prod.altura_cm)} cm{tags_sep}
                            </div>
                            """
                        )
                        rc2.number_input(
                            f"Quantidade de {prod.nome}",
                            min_value=1,
                            max_value=100,
                            step=1,
                            key=f"qtd_item_{pid}",
                            on_change=_atualizar_qtd_item,
                            args=(pid,),
                            label_visibility="collapsed",
                        )
                        rc3.html(f'<div class="cart-sub">{_fmt_num(prod.volume_litros * int(qtd), 2)} L</div>')
                        rc4.button(
                            "Remover",
                            width="stretch",
                            key=f"btn_rem_{pid}",
                            on_click=_remover_item_do_pedido,
                            args=(pid,),
                        )
                        st.html('<div class="cart-sep"></div>')

                folga_c1, folga_c2 = st.columns([2.1, 1.0], gap="small", vertical_alignment="bottom")
                fator_folga = folga_c1.slider(
                    "Folga interna para acomodação",
                    min_value=1.00,
                    max_value=2.00,
                    value=1.20,
                    step=0.05,
                    help="Folga multiplicativa sobre o volume dos itens (1,20 = +20% para proteção interna).",
                    key="slider_fator_folga",
                )
                folga_c2.button(
                    "Limpar pedido",
                    width="stretch",
                    key="btn_limpar_pedido",
                    on_click=_limpar_pedido,
                )

                carga = calcular_restricoes_catalogo(st.session_state["pedido"], fator_folga=fator_folga)
                v0 = carga.volume_exigido_m3
                z_min_catalogo = carga.altura_minima_m if carga.altura_minima_m > 0 else None
            else:
                volume_litros = st.slider(
                    "Volume útil obrigatório V (Litros)",
                    min_value=5.0,
                    max_value=300.0,
                    value=64.0,
                    step=1.0,
                    key="slider_volume_manual",
                )
                v0 = volume_litros / 1000.0

        # BLOCO 02 SIMPLIFICADO: ALTURA, TIPO DE PAPELÃO E CAIXA COMUM
        with st.container(border=True):
            st.html('<span class="sec-tag">02 // ALTURA, PAPELÃO E CAIXA DE COMPARAÇÃO</span>')

            # 1. Limite de altura da caixa (3 opções simples em linguagem do dia a dia)
            opcao_altura = st.radio(
                "1. Limite de altura da caixa",
                options=[
                    "Automática (sem limite)",
                    "Respeitar altura dos itens e prateleira",
                    "Altura fixa",
                ],
                index=1,
                key="rad_limite_altura",
            )

            z_min_usado: float | None = None
            z_max_usado: float | None = None
            z_fixo_usado: float | None = None
            modo_altura: ModoAltura = "intervalo"

            if opcao_altura == "Automática (sem limite)":
                modo_altura = "irrestrito"
            elif opcao_altura == "Respeitar altura dos itens e prateleira":
                modo_altura = "intervalo"
                alt_c1, alt_c2 = st.columns(2, gap="small")
                if origem_carga == "Catálogo Multiutilidades (250 SKUs)" and z_min_catalogo is not None:
                    usar_z_min = alt_c1.checkbox(
                        f"Altura mínima dos itens ({_fmt_num(z_min_catalogo * 100)} cm)",
                        value=True,
                        key="chk_usar_z_min",
                    )
                    if usar_z_min:
                        z_min_usado = z_min_catalogo
                else:
                    usar_z_min_man = alt_c1.checkbox("Definir altura mínima", value=False, key="chk_z_min_man")
                    if usar_z_min_man:
                        z_min_cm = alt_c1.slider("Altura mínima (cm)", 5.0, 80.0, 15.0, 0.5, key="sld_z_min_man")
                        z_min_usado = z_min_cm / 100.0

                usar_z_max = alt_c2.checkbox(
                    "Limitar altura da prateleira",
                    value=(origem_carga == "Volume Manual (Clássico)"),
                    key="chk_usar_z_max",
                )
                if usar_z_max:
                    z_max_cm = alt_c2.slider(
                        "Altura máxima da prateleira (cm)",
                        min_value=10.0,
                        max_value=100.0,
                        value=35.0 if origem_carga == "Catálogo Multiutilidades (250 SKUs)" else 25.0,
                        step=0.5,
                        key="sld_z_max",
                    )
                    z_max_usado = z_max_cm / 100.0
            else:
                modo_altura = "altura_fixa"
                padrao_h = (
                    float(round(z_min_catalogo * 100.0, 1))
                    if (origem_carga == "Catálogo Multiutilidades (250 SKUs)" and z_min_catalogo is not None)
                    else 25.0
                )
                h_cm = st.slider(
                    "Altura fixa desejada (cm)",
                    min_value=5.0,
                    max_value=100.0,
                    value=padrao_h,
                    step=0.5,
                    key="sld_altura_fixa",
                )
                z_fixo_usado = h_cm / 100.0

            st.divider()

            # 2. Tipo de papelão (escolha limpa entre 3 perfis de mercado)
            opcoes_papelao = [
                PERFIS_CUSTO_MERCADO["onda_simples"].rotulo_curto,
                PERFIS_CUSTO_MERCADO["onda_dupla"].rotulo_curto,
                PERFIS_CUSTO_MERCADO["tripla_onda"].rotulo_curto,
            ]
            escolha_papelao = st.selectbox(
                "2. Tipo de papelão",
                options=opcoes_papelao,
                key="tipo_papelao",
            )
            perfil_id_escolhido = PERFIL_POR_ROTULO[escolha_papelao]
            perfil_obj = PERFIS_CUSTO_MERCADO[perfil_id_escolhido]
            custos = perfil_obj.parametros
            nome_perfil_ativo = perfil_obj.nome

            if carga is not None and carga.exige_reforco_estrutural:
                if perfil_id_escolhido == "onda_simples":
                    st.html(
                        '<div class="hint-line">Sugestão: há itens frágeis ou pesados neste pedido — '
                        'recomenda-se Papelão Onda Dupla (Reforçado).</div>'
                    )
                else:
                    st.html(
                        '<div class="hint-line">Reforço estrutural ativo para itens frágeis/pesados '
                        '(fundo reforçado + aba de fechamento 15%).</div>'
                    )

            # 3. Comparação com caixa comum (em expander discreto — 3:2 por padrão)
            with st.expander("3. Comparar com caixa comum 3:2 (ajustar referência)", expanded=False):
                modo_ref = st.radio(
                    "Referência de mercado",
                    options=[
                        "Caixa comum 3:2 (padrão)",
                        "Caixa alongada 2:1",
                        "Medidas manuais (cm)",
                    ],
                    index=0,
                    key="rad_caixa_ref",
                )
                if modo_ref == "Medidas manuais (cm)":
                    rm1, rm2, rm3 = st.columns(3, gap="small")
                    x_base_cm = rm1.number_input("Comprimento (cm)", 1.0, 300.0, 80.0, 1.0, key="num_xb")
                    y_base_cm = rm2.number_input("Largura (cm)", 1.0, 300.0, 40.0, 1.0, key="num_yb")
                    z_base_cm = rm3.number_input("Altura (cm)", 1.0, 300.0, 20.0, 1.0, key="num_zb")

    # -----------------------------------------------------------------------
    # Validação e execução do núcleo matemático (otimizacao_embalagem.py)
    # -----------------------------------------------------------------------
    if v0 <= 0.0:
        with col_calc:
            st.warning(
                "Adicione ao menos um produto ou carregue um preset ao lado para calcular a embalagem ótima.",
                title="Pedido sem itens",
            )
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
        with col_calc:
            st.error(
                f"{err}\n\nAumente a altura máxima da prateleira, remova o item mais alto "
                "ou mude o limite de altura para Automática.",
                title="Configuração inviável",
            )
        st.stop()

    # Caixa comum de referência
    if modo_ref == "Medidas manuais (cm)":
        x_b, y_b, z_b = x_base_cm / 100.0, y_base_cm / 100.0, z_base_cm / 100.0
        rotulo_conv = "Caixa Comum (Manual)"
    else:
        razao_ref = 1.5 if "3:2" in modo_ref else 2.0
        z_ref_base = z_min_usado if z_min_usado is not None else min(ana["z_opt"], ana["lado_cubo"] * 0.72)
        if z_max_usado is not None:
            z_ref_base = min(z_ref_base, z_max_usado)
        x_b, y_b, z_b = _caixa_convencional(v0, z_ref_base, razao_xy=razao_ref)
        rotulo_conv = f"Caixa Comum (Base {'3:2' if razao_ref == 1.5 else '2:1'})"

    vol_base_l = x_b * y_b * z_b * 1000.0
    area_base = area_total(x_b, y_b, z_b)
    custo_base = custo_caixa(x_b, y_b, z_b, custos)

    economia_abs = custo_base - ana["custo_opt"]
    economia_pct = (economia_abs / custo_base * 100.0) if custo_base > 0 else 0.0
    diff_dim_cm = (
        max(
            abs(ana["x_opt"] - num["x_num"]),
            abs(ana["y_opt"] - num["y_num"]),
            abs(ana["z_opt"] - num["z_num"]),
        )
        * 100.0
    )

    # Painel direito: KPIs em linha única + explicação direta + desenho 3D sobre papel milimetrado
    with col_calc:
        with st.container(key="painel_milimetrado"):
            st.html('<span class="sec-tag accent">03 // RESULTADO ÓTIMO E PROJEÇÃO ISOMÉTRICA</span>')

            dim_str = f"{_fmt_num(ana['x_opt']*100)} × {_fmt_num(ana['y_opt']*100)} × {_fmt_num(ana['z_opt']*100)} cm"
            sub_vol = (
                f"{carga.total_unidades} un · folga {_fmt_num(carga.fator_folga, 2)}x"
                if carga is not None
                else "Entrada manual"
            )
            explicacao_pratica = _explicar_resultado_pratico(ana, custos, carga)

            st.html(
                f"""
                <div class="kpi-grid">
                    <div class="kpi-cell">
                        <div class="kpi-label">Dimensões Ótimas</div>
                        <div class="kpi-val">{dim_str}</div>
                        <div class="kpi-sub">razão {_fmt_num(ana['x_opt']/ana['z_opt'], 2)} : {_fmt_num(ana['y_opt']/ana['z_opt'], 2)} : 1</div>
                    </div>
                    <div class="kpi-cell">
                        <div class="kpi-label">Volume Exigido</div>
                        <div class="kpi-val">{_fmt_num(v0*1000, 1)} L</div>
                        <div class="kpi-sub">{sub_vol}</div>
                    </div>
                    <div class="kpi-cell">
                        <div class="kpi-label">Custo Ótimo</div>
                        <div class="kpi-val orange">{_formatar_reais(ana['custo_opt'])}</div>
                        <div class="kpi-sub">Área: {_fmt_num(ana['area_material_opt'], 3)} m&sup2;</div>
                    </div>
                    <div class="kpi-cell highlight">
                        <div class="kpi-label">Economia</div>
                        <div class="kpi-val orange">{_fmt_num(economia_pct, 2)}%</div>
                        <div class="kpi-sub"><span class="kpi-strike">{_formatar_reais(custo_base)}</span> (-{_formatar_reais(economia_abs)})</div>
                    </div>
                </div>
                <div class="explain-strip">
                    {explicacao_pratica}
                    <div class="explain-foot">
                        Material: {nome_perfil_ativo} &nbsp;|&nbsp;
                        Validação numérica SLSQP: {"OK" if num['sucesso'] else "Verificar"} (desvio {_fmt_num(diff_dim_cm, 4)} cm)
                    </div>
                </div>
                """
            )

            fig_3d = _desenhar_caixa_isometrica_3d(
                ana["x_opt"] * 100.0,
                ana["y_opt"] * 100.0,
                ana["z_opt"] * 100.0,
                f"CAIXA ÓTIMA | V = {_fmt_num(v0*1000, 1)} L | {nome_perfil_ativo.upper()}",
                paleta,
            )
            st.pyplot(
                fig_3d,
                width="stretch",
                alt="Desenho isométrico 3D proporcional da caixa ótima em papelão kraft com fita adesiva laranja e cotas x, y e z",
            )
            plt.close(fig_3d)

            st.html(
                f"""
                <div class="lot-strip">
                    <div class="lot-box">
                        <div class="lot-title">Unitário (Ótima vs. Comum)</div>
                        <div class="lot-num">{_formatar_reais(ana['custo_opt'])} vs. {_formatar_reais(custo_base)}</div>
                        <div class="lot-save">Ganho: {_formatar_reais(economia_abs)} / caixa</div>
                    </div>
                    <div class="lot-box">
                        <div class="lot-title">Lote 1.000 Pedidos</div>
                        <div class="lot-num">{_formatar_reais(ana['custo_opt'] * 1000)}</div>
                        <div class="lot-save">Economia: {_formatar_reais(economia_abs * 1000)}</div>
                    </div>
                    <div class="lot-box">
                        <div class="lot-title">Lote 10.000 Pedidos</div>
                        <div class="lot-num">{_formatar_reais(ana['custo_opt'] * 10000)}</div>
                        <div class="lot-save">Economia: {_formatar_reais(economia_abs * 10000)}</div>
                    </div>
                </div>
                """
            )

        if carga is not None and carga.item_mais_alto is not None:
            if ana["x_opt"] < carga.maior_dimensao_horizontal_m and ana["y_opt"] < carga.maior_dimensao_horizontal_m:
                st.warning(
                    f"O item mais comprido do pedido mede {_fmt_num(carga.maior_dimensao_horizontal_m * 100)} cm na horizontal, "
                    f"enquanto a base calculada ficou em {_fmt_num(ana['x_opt'] * 100)} × {_fmt_num(ana['y_opt'] * 100)} cm. "
                    "Aumente a folga interna ou limite a altura máxima para alargar a base.",
                    title="Atenção ao comprimento de item rígido",
                )

# ---------------------------------------------------------------------------
# ABA 2 — SENSIBILIDADE & COMPARATIVO
# ---------------------------------------------------------------------------
with tab_sensibilidade:
    ink = str(paleta["ink"])
    tape = str(paleta["tape"])
    card_bg = str(paleta["card"])
    bg_col = str(paleta["bg"])
    chart_ref = str(paleta["chart_ref"])

    st.html('<span class="sec-tag">01 // CURVAS DE CUSTO E SENSIBILIDADE GEOMÉTRICA</span>')
    g_col1, g_col2 = st.columns(2, gap="medium")

    with g_col1:
        with st.container(border=True):
            z_ref = ana["z_opt"]
            x_min_plot = max(0.03, ana["x_opt"] * 0.40)
            x_max_plot = max(ana["x_opt"] * 2.20, x_min_plot + 0.20)
            x_grid = np.linspace(x_min_plot, x_max_plot, 300)
            y_grid = v0 / (x_grid * z_ref)
            custo_grid = np.array([custo_caixa(x, y, z_ref, custos) for x, y in zip(x_grid, y_grid)])

            fig1, ax1 = plt.subplots(figsize=(6.4, 4.1), dpi=130)
            fig1.patch.set_facecolor(card_bg)
            _aplicar_estilo_eixo(ax1, paleta)
            ax1.plot(
                x_grid * 100.0,
                custo_grid,
                color=ink,
                linewidth=2.0,
                label=f"C(x) com z = {_fmt_num(z_ref * 100)} cm",
            )
            ax1.axvline(ana["x_opt"] * 100.0, color=tape, linestyle=":", linewidth=1.2)
            ax1.scatter(
                [ana["x_opt"] * 100.0],
                [ana["custo_opt"]],
                color=tape,
                edgecolor=ink,
                s=64,
                zorder=5,
                label=f"Ótimo: x* = {_fmt_num(ana['x_opt'] * 100)} cm ({_formatar_reais(ana['custo_opt'])})",
            )
            ax1.set_title(
                "CUSTO TOTAL C(x) NA ALTURA ÓTIMA ATUAL",
                fontfamily="monospace",
                fontsize=9.3,
                fontweight="bold",
                color=ink,
                loc="left",
                pad=10,
            )
            ax1.set_xlabel("Comprimento x (cm)", fontfamily="monospace", fontsize=8.5, color=ink)
            ax1.set_ylabel("Custo Unitário (R$)", fontfamily="monospace", fontsize=8.5, color=ink)
            leg1 = ax1.legend(frameon=True, facecolor=bg_col, edgecolor=ink, fontsize=8.0)
            for txt in leg1.get_texts():
                txt.set_color(ink)
            plt.tight_layout()
            st.pyplot(fig1, width="stretch", alt="Gráfico de custo total em função do comprimento x na altura ótima atual")
            plt.close(fig1)

    with g_col2:
        with st.container(border=True):
            z_low_plot = max(0.05, min(ana["z_opt"], ana["z_irrestrito"]) * 0.45)
            z_high_plot = max(ana["z_opt"], ana["z_irrestrito"]) * 1.65
            if z_min_usado is not None:
                z_low_plot = min(z_low_plot, z_min_usado * 0.75)
                z_high_plot = max(z_high_plot, z_min_usado * 1.35)
            if z_max_usado is not None:
                z_low_plot = min(z_low_plot, z_max_usado * 0.75)
                z_high_plot = max(z_high_plot, z_max_usado * 1.35)

            z_grid = np.linspace(z_low_plot, z_high_plot, 240)
            custos_z = [
                resolver_otimizacao_analitica(v0=v0, custos=custos, modo_altura="altura_fixa", z_fixo=float(zg))["custo_opt"]
                for zg in z_grid
            ]

            fig2, ax2 = plt.subplots(figsize=(6.4, 4.1), dpi=130)
            fig2.patch.set_facecolor(card_bg)
            _aplicar_estilo_eixo(ax2, paleta)
            ax2.plot(z_grid * 100.0, custos_z, color=ink, linewidth=2.0, label="Custo mínimo para cada altura z")
            ax2.axvline(
                ana["z_irrestrito"] * 100.0,
                linestyle=":",
                color=chart_ref,
                linewidth=1.3,
                label=f"z livre ({_fmt_num(ana['z_irrestrito'] * 100)} cm)",
            )
            if z_min_usado is not None:
                ax2.axvline(
                    z_min_usado * 100.0,
                    linestyle="--",
                    color=tape,
                    linewidth=1.3,
                    label=f"z_min ({_fmt_num(z_min_usado * 100)} cm)",
                )
            if z_max_usado is not None:
                ax2.axvline(
                    z_max_usado * 100.0,
                    linestyle="-.",
                    color=chart_ref,
                    linewidth=1.3,
                    label=f"z_max ({_fmt_num(z_max_usado * 100)} cm)",
                )
            ax2.scatter(
                [ana["z_opt"] * 100.0],
                [ana["custo_opt"]],
                color=tape,
                edgecolor=ink,
                s=64,
                zorder=5,
                label=f"Atual (z* = {_fmt_num(ana['z_opt'] * 100)} cm)",
            )
            ax2.set_title(
                "SENSIBILIDADE DO CUSTO ÓTIMO À ALTURA z",
                fontfamily="monospace",
                fontsize=9.3,
                fontweight="bold",
                color=ink,
                loc="left",
                pad=10,
            )
            ax2.set_xlabel("Altura z (cm)", fontfamily="monospace", fontsize=8.5, color=ink)
            ax2.set_ylabel("Custo Mínimo (R$)", fontfamily="monospace", fontsize=8.5, color=ink)
            leg2 = ax2.legend(frameon=True, facecolor=bg_col, edgecolor=ink, fontsize=7.6)
            for txt in leg2.get_texts():
                txt.set_color(ink)
            plt.tight_layout()
            st.pyplot(fig2, width="stretch", alt="Gráfico de sensibilidade do custo mínimo em função da altura z")
            plt.close(fig2)

    st.html('<span class="sec-tag">02 // DECOMPOSIÇÃO DE CUSTO POR FACE</span>')
    det = ana["detalhe_custo"]
    dec_col1, dec_col2 = st.columns([1.25, 1.0], gap="medium")

    with dec_col1:
        with st.container(border=True):
            rotulos_faces = [
                "Laterais Esq./Dir. (2yz)",
                "Laterais Frente/Fundo (2xz)",
                "Tampa + Aba (xy)",
                "Base (xy)",
            ]
            valores_faces = [
                det["custo_laterais_y"],
                det["custo_laterais_x"],
                det["custo_tampa"],
                det["custo_base"],
            ]
            cores_barras = list(paleta["bar_colors"])  # type: ignore[arg-type]

            fig3, ax3 = plt.subplots(figsize=(6.8, 3.0), dpi=130)
            fig3.patch.set_facecolor(card_bg)
            _aplicar_estilo_eixo(ax3, paleta)
            barras = ax3.barh(
                rotulos_faces,
                valores_faces,
                color=cores_barras,
                edgecolor=ink,
                linewidth=0.9,
                height=0.58,
            )
            max_v = max(valores_faces) if valores_faces else 1.0
            ax3.set_xlim(0.0, max_v * 1.32)
            for barra, val in zip(barras, valores_faces):
                pct = (val / det["custo_total"] * 100.0) if det["custo_total"] > 0 else 0.0
                ax3.text(
                    val + max_v * 0.02,
                    barra.get_y() + barra.get_height() / 2.0,
                    f"{_formatar_reais(val)} ({_fmt_num(pct)}%)",
                    va="center",
                    ha="left",
                    fontfamily="monospace",
                    fontsize=8.2,
                    color=ink,
                )
            ax3.set_title(
                "COMPOSIÇÃO FINANCEIRA POR REGIÃO DA CAIXA",
                fontfamily="monospace",
                fontsize=9.1,
                fontweight="bold",
                color=ink,
                loc="left",
                pad=8,
            )
            ax3.set_xlabel("Custo (R$)", fontfamily="monospace", fontsize=8.3, color=ink)
            plt.tight_layout()
            st.pyplot(fig3, width="stretch", alt="Gráfico de barras horizontais da decomposição de custo por face da caixa ótima")
            plt.close(fig3)

    with dec_col2:
        with st.container(border=True):
            st.html(
                f"""
                <div class="kpi-grid" style="grid-template-columns: repeat(2, minmax(0, 1fr)); margin-bottom: 0.45rem;">
                    <div class="kpi-cell">
                        <div class="kpi-label">Base (xy)</div>
                        <div class="kpi-val">{_formatar_reais(det['custo_base'])}</div>
                        <div class="kpi-sub">{_formatar_reais(custos.custo_base)}/m&sup2;</div>
                    </div>
                    <div class="kpi-cell">
                        <div class="kpi-label">Tampa + Aba (xy)</div>
                        <div class="kpi-val orange">{_formatar_reais(det['custo_tampa'])}</div>
                        <div class="kpi-sub">{_formatar_reais(custos.custo_tampa)}/m&sup2; | aba +{custos.fator_aba_tampa*100:.0f}%</div>
                    </div>
                    <div class="kpi-cell">
                        <div class="kpi-label">Laterais Frente/Fundo</div>
                        <div class="kpi-val">{_formatar_reais(det['custo_laterais_x'])}</div>
                        <div class="kpi-sub">{_formatar_reais(custos.custo_lateral_x)}/m&sup2; (2xz)</div>
                    </div>
                    <div class="kpi-cell">
                        <div class="kpi-label">Laterais Esq./Dir.</div>
                        <div class="kpi-val">{_formatar_reais(det['custo_laterais_y'])}</div>
                        <div class="kpi-sub">{_formatar_reais(custos.custo_lateral_y)}/m&sup2; (2yz)</div>
                    </div>
                </div>
                <div class="hint-line" style="margin-bottom:0;">
                    Área geométrica: {_fmt_num(det['area_geometrica'], 4)} m&sup2; &nbsp;|&nbsp;
                    Área de material (c/ aba): {_fmt_num(det['area_material'], 4)} m&sup2;
                </div>
                """
            )

    st.html('<span class="sec-tag">03 // COMPARATIVO FINANCEIRO DOS 4 CENÁRIOS</span>')
    custo_ref_opt = ana["custo_opt"]

    def _linha_cenario(
        nome: str,
        x_m: float,
        y_m: float,
        z_m: float,
        vol_l: float,
        area_geom: float,
        custo_u: float,
    ) -> list[str]:
        dif_pct = ((custo_u - custo_ref_opt) / custo_ref_opt * 100.0) if custo_ref_opt > 0 else 0.0
        delta_txt = "Referência (0,00%)" if abs(dif_pct) < 1e-6 else f"{dif_pct:+.2f}%".replace(".", ",")
        return [
            nome,
            f"{_fmt_num(x_m * 100)} × {_fmt_num(y_m * 100)} × {_fmt_num(z_m * 100)}",
            f"{_fmt_num(vol_l, 2)} L",
            f"{_fmt_num(area_geom, 4)} m²",
            _formatar_reais(custo_u),
            _formatar_reais(custo_u * 1000.0),
            _formatar_reais(custo_u * 10000.0),
            delta_txt,
        ]

    _renderizar_tabela_html(
        colunas=[
            "Cenário",
            "Dimensões x·y·z (cm)",
            "Volume",
            "Área Geom.",
            "Custo Unit.",
            "Lote 1.000",
            "Lote 10.000",
            "Delta vs. Ótima",
        ],
        linhas=[
            _linha_cenario("Caixa Ótima (Solução Atual)", ana["x_opt"], ana["y_opt"], ana["z_opt"], v0 * 1000.0, ana["area_opt"], ana["custo_opt"]),
            _linha_cenario(rotulo_conv, x_b, y_b, z_b, vol_base_l, area_base, custo_base),
            _linha_cenario("Cubo Teórico (x = y = z)", ana["lado_cubo"], ana["lado_cubo"], ana["lado_cubo"], v0 * 1000.0, ana["area_cubo"], ana["custo_cubo"]),
            _linha_cenario("Ótimo 3D Livre (sem limite z)", ana["x_irrestrito"], ana["y_irrestrito"], ana["z_irrestrito"], v0 * 1000.0, ana["area_irrestrita"], ana["custo_irrestrito"]),
        ],
        idx_destaque=0,
    )

# ---------------------------------------------------------------------------
# ABA 3 — PROVA MATEMÁTICA (CÁLCULO II)
# ---------------------------------------------------------------------------
with tab_prova:
    a, b, d = custos.coef_xy, custos.coef_xz, custos.coef_yz

    with st.container(border=True):
        st.html('<span class="sec-tag">01 // FORMULAÇÃO DO PROBLEMA DE OTIMIZAÇÃO</span>')
        st.latex(rf"\min_{{x, y, z > 0}} \; C(x, y, z) = {a:.2f}\,xy + {b:.2f}\,xz + {d:.2f}\,yz")
        st.latex(
            rf"a = c_{{\text{{base}}}} + c_{{\text{{tampa}}}}(1 + f_{{\text{{aba}}}}) = "
            rf"{custos.custo_base:.2f} + {custos.custo_tampa:.2f}(1 + {custos.fator_aba_tampa:.2f}) = {a:.2f}, \qquad "
            rf"b = 2c_{{\text{{lat}},x}} = {b:.2f}, \qquad d = 2c_{{\text{{lat}},y}} = {d:.2f}"
        )
        if carga is not None:
            st.latex(
                rf"\text{{sujeito a}} \quad g(x,y,z) = xyz - V = 0, \qquad "
                rf"V = \left(\sum_{{i=1}}^{{{len(carga.itens)}}} q_i v_i\right)\cdot f_{{\text{{folga}}}} = "
                rf"{carga.volume_produtos_m3:.5f} \times {carga.fator_folga:.2f} = {v0:.5f}\;\text{{m}}^3"
            )
        else:
            st.latex(rf"\text{{sujeito a}} \quad g(x,y,z) = xyz - V = 0, \qquad V = {v0:.5f}\;\text{{m}}^3")

        if ana["restricao_ativa"] == "altura_fixa":
            st.latex(
                rf"\text{{Restrição de altura fixa:}} \quad z = h = {ana['z_opt']:.4f}\;\text{{m}} \implies x \cdot y \cdot h = V"
            )
        elif z_min_usado is not None or z_max_usado is not None:
            partes_z: list[str] = []
            if z_min_usado is not None:
                partes_z.append(rf"z_{{\min}} = {z_min_usado:.4f} \le z")
            if z_max_usado is not None:
                partes_z.append(rf"z \le {z_max_usado:.4f} = z_{{\max}}")
            st.latex(r"\text{Restrições de altura (em metros):} \quad " + r", \qquad ".join(partes_z))
        else:
            st.latex(r"\text{Restrição de altura:} \quad \text{irrestrita } (z > 0)")

    with st.container(border=True):
        st.html('<span class="sec-tag">02 // MULTIPLICADORES DE LAGRANGE, CONDIÇÕES KKT E INTERPRETAÇÃO ECONÔMICA</span>')
        st.caption(f"Regime formal identificado: {ana['regime']}")
        if ana["restricao_ativa"] == "nenhuma":
            st.latex(r"\mathcal{L}(x, y, z, \lambda) = a\,xy + b\,xz + d\,yz - \lambda(xyz - V)")
            st.latex(
                r"\nabla C = \lambda \nabla g \iff "
                r"\begin{cases} ay + bz = \lambda yz \\ ax + dz = \lambda xz \\ bx + dy = \lambda xy \\ xyz = V \end{cases} "
                r"\implies \frac{x}{d} = \frac{y}{b} = \frac{z}{a} = k = \left(\frac{V}{abd}\right)^{1/3}, \quad \lambda^* = \frac{2}{k}"
            )
        else:
            st.markdown(
                f"Com altura restrita em $z = h = {ana['z_opt']:.4f}\\,\\text{{m}}$ "
                f"(regime `{ana['restricao_ativa']}`), o sistema reduz-se a Lagrange 2D em $(x, y)$:"
            )
            st.latex(r"\mathcal{L}_2(x, y, \lambda) = a\,xy + b h\,x + d h\,y - \lambda(x y h - V)")
            st.latex(
                r"\begin{cases} ay + bh = \lambda y h \\ ax + dh = \lambda x h \\ x y h = V \end{cases} "
                r"\implies b x = d y \implies "
                r"x^* = \sqrt{\frac{d V}{b h}}, \quad y^* = \sqrt{\frac{b V}{d h}}, \quad \lambda^* = \frac{a}{h} + \sqrt{\frac{b d h}{V}}"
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

        if ana["restricao_ativa"] == "z_min":
            st.latex(
                rf"\mu_{{\min}} = (bx^* + dy^*) - \lambda^* x^* y^* = {ana['mu_min']:.4f}\;\text{{R\$/m}} "
                rf"\quad (\approx \text{{R\$ }}{ana['mu_min']/100.0:.4f}\;\text{{por cm reduzido em }} z_{{\min}})"
            )
        elif ana["restricao_ativa"] == "z_max":
            st.latex(
                rf"\mu_{{\max}} = \lambda^* x^* y^* - (bx^* + dy^*) = {ana['mu_max']:.4f}\;\text{{R\$/m}} "
                rf"\quad (\approx \text{{R\$ }}{ana['mu_max']/100.0:.4f}\;\text{{por cm ganho em }} z_{{\max}})"
            )
        else:
            st.latex(r"\mu_{\min} = 0, \qquad \mu_{\max} = 0")

        st.latex(
            rf"\left\| \nabla C - \lambda^* \nabla g + (\mu_{{\max}} - \mu_{{\min}})\,e_3 \right\|_2 = {ana['norma_residuo_kkt']:.2e}"
        )

        st.markdown(
            f"**Interpretação econômica:** cada litro adicional de volume útil na embalagem custa "
            f"marginalmente `{_formatar_reais(ana['preco_sombra_por_litro'], 4)}/L` (`{_formatar_reais(ana['lambda_opt'])}/m³`)."
        )

    with st.container(border=True):
        st.html('<span class="sec-tag">03 // ANÁLISE DE 2ª ORDEM: HESSIANA REDUZIDA E HESSIANAS ORLADAS</span>')
        h3d = ana["segunda_ordem_3d"]
        col_h1, col_h2 = st.columns(2, gap="medium")

        with col_h1:
            st.markdown(
                "**Hessiana Reduzida 2×2** de $F(x,y) = a\\,xy + \\frac{bV}{y} + \\frac{dV}{x}$ no ponto crítico irrestrito:"
            )
            st.latex(rf"H_F = {_formatar_matriz_latex(h3d['hessiana_reduzida'], 2)}")
            st.markdown(
                f"- $F_{{xx}} = {h3d['f_xx']:.4f} > 0$\n"
                f"- $\\det(H_F) = {h3d['det_hessiana_reduzida']:.4f} > 0$\n"
                f"- Autovalores: `{h3d['autovalores_reduzida'][0]:.4f}` e `{h3d['autovalores_reduzida'][1]:.4f}` (definida positiva)"
            )

        with col_h2:
            st.markdown("**Hessiana Orlada 3D (4×4)** ($n = 3$ variáveis, $m = 1$ restrição):")
            st.latex(rf"\bar{{H}}_{{3D}} = {_formatar_matriz_latex(h3d['hessiana_orlada'], 3)}")
            st.markdown(
                f"- Menor principal líder $3\\times 3$: $|\\bar{{H}}_3| = {h3d['menor_orlada_3']:.6f} < 0$\n"
                f"- Determinante $4\\times 4$: $|\\bar{{H}}_4| = {h3d['menor_orlada_4']:.6f} < 0$\n"
                f"- Sinal esperado para mínimo condicionado: $(-1)^m = (-1)^1 = -1$ (satisfeito)"
            )

        if ana["restricao_ativa"] != "nenhuma":
            h2d = ana["segunda_ordem_ativa"]
            st.divider()
            st.markdown(f"**Hessiana Orlada 2D (3×3) e Convexidade 1D na Fronteira Ativa ($z = {_fmt_num(ana['z_opt'] * 100)}$ cm):**")
            st.latex(
                rf"\bar{{H}}_{{2D}} = {_formatar_matriz_latex(h2d['hessiana_orlada_2d'], 4)}, \qquad "
                rf"\det(\bar{{H}}_{{2D}}) = {h2d['det_orlada_2d']:.6f} < 0, \qquad "
                rf"\phi''(x^*) = \frac{{2 d V}}{{(x^*)^3}} = {h2d['derivada_segunda_1d']:.4f} > 0"
            )

        st.html(
            f"""
            <div class="verdict-box">
                <strong>VEREDITO DE 2ª ORDEM:</strong> {ana['segunda_ordem_ativa']['justificativa']}
            </div>
            """
        )

    with st.container(border=True):
        st.html('<span class="sec-tag accent">04 // VALIDAÇÃO CRUZADA: ANALÍTICO (LAGRANGE/KKT) VS. NUMÉRICO (SLSQP)</span>')
        _renderizar_tabela_html(
            colunas=["Grandeza", "Analítico (Lagrange/KKT)", "Numérico (SLSQP)", "Diferença Absoluta"],
            linhas=[
                [
                    "Comprimento x (cm)",
                    f"{ana['x_opt'] * 100:.4f}",
                    f"{num['x_num'] * 100:.4f}",
                    f"{abs(ana['x_opt'] - num['x_num']) * 100:.6f} cm",
                ],
                [
                    "Largura y (cm)",
                    f"{ana['y_opt'] * 100:.4f}",
                    f"{num['y_num'] * 100:.4f}",
                    f"{abs(ana['y_opt'] - num['y_num']) * 100:.6f} cm",
                ],
                [
                    "Altura z (cm)",
                    f"{ana['z_opt'] * 100:.4f}",
                    f"{num['z_num'] * 100:.4f}",
                    f"{abs(ana['z_opt'] - num['z_num']) * 100:.6f} cm",
                ],
                [
                    "Volume obtido (L)",
                    f"{ana['x_opt'] * ana['y_opt'] * ana['z_opt'] * 1000:.6f}",
                    f"{num['volume_obtido'] * 1000:.6f}",
                    f"{num['erro_volume'] * 1000:.2e} L",
                ],
                [
                    "Área efetiva de material (m²)",
                    f"{ana['area_material_opt']:.6f}",
                    f"{num['area_material_num']:.6f}",
                    f"{abs(ana['area_material_opt'] - num['area_material_num']):.2e} m²",
                ],
                [
                    "Custo total ótimo (R$)",
                    f"{ana['custo_opt']:.6f}",
                    f"{num['custo_num']:.6f}",
                    f"{abs(ana['custo_opt'] - num['custo_num']):.2e} R$",
                ],
            ],
        )
        st.caption(
            f"Status do otimizador scipy.optimize.minimize (SLSQP): "
            f"{'Sucesso' if num['sucesso'] else 'Falha'} — {num['mensagem']}."
        )
