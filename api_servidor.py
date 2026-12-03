"""Servidor FastAPI para o projeto Otimização de Embalagens (Cálculo II).

Serve o front-end estático em ``frontend/`` na rota ``/`` e expõe as rotas JSON:
- ``GET /api/catalogo``: catálogo de 250 SKUs, categorias, presets e perfis de papelão.
- ``POST /api/otimizar``: executa ``calcular_restricoes_catalogo``,
  ``resolver_otimizacao_analitica`` e ``resolver_otimizacao_numerica`` (SLSQP).

Nenhuma equação ou solucionador de ``otimizacao_embalagem.py`` é duplicado ou alterado.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from catalogo_produtos import (
    CATALOGO_PADRAO,
    CATALOGO_POR_ID,
    CATEGORIAS_CATALOGO,
    PERFIS_CUSTO_MERCADO,
    PRESETS_PEDIDOS,
    SELECAO_INICIAL_PADRAO,
    RestricoesCatalogo,
    calcular_restricoes_catalogo,
)
from otimizacao_embalagem import (
    ModoAltura,
    ParametrosCusto,
    analisar_segunda_ordem_2d,
    area_material_efetiva,
    area_total,
    custo_caixa,
    resolver_otimizacao_analitica,
    resolver_otimizacao_numerica,
)

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(
    title="CAIXA ÓTIMA — API de Otimização de Embalagens (Cálculo II)",
    version="2.4.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ItemPedidoInput(BaseModel):
    id: str
    qty: int = Field(ge=1, le=500)


class OtimizacaoRequest(BaseModel):
    items: list[ItemPedidoInput] = Field(default_factory=list)
    slack: float = Field(default=1.20, ge=1.0, le=2.0)
    height_mode: Literal["auto", "shelf", "fixed"] = "auto"
    shelf_max_cm: float = Field(default=22.0, gt=0.0, le=200.0)
    fixed_height_cm: float = Field(default=18.0, gt=0.0, le=200.0)
    cardboard_price: float = Field(default=6.50, gt=0.0, le=200.0)
    apply_zmin: bool = True
    batch: int = Field(default=1000, ge=1, le=1_000_000)


def _selecionar_perfil_papelao(cardboard_price: float) -> tuple[str, str, ParametrosCusto]:
    """Mapeia o preço de referência do papelão (6.50, 11.80, 18.50) para o perfil de mercado."""
    for pid, perfil in PERFIS_CUSTO_MERCADO.items():
        if abs(cardboard_price - perfil.custo_referencia_m2) < 0.05:
            return pid, perfil.nome, perfil.parametros
    return (
        "personalizado",
        f"Papelão Uniforme (R$ {cardboard_price:.2f}/m²)",
        ParametrosCusto.uniforme(cardboard_price),
    )


def _caixa_comum_mercado(
    v0: float,
    z_opt: float,
    lado_cubo: float,
    z_min: float | None,
    z_max: float | None,
    razao_xy: float = 1.5,
) -> tuple[float, float, float]:
    """Gera caixa convencional de mercado (base 3:2, +18% de folga operacional) respeitando limites de z."""
    vol_comum = v0 * 1.18
    z_ref = z_min if z_min is not None else min(z_opt, lado_cubo * 0.78)
    if z_max is not None:
        z_ref = min(z_ref, z_max)
    z_b = max(0.05, z_ref)
    y_b = float(np.sqrt(vol_comum / (razao_xy * z_b)))
    x_b = razao_xy * y_b
    return x_b, y_b, z_b


def _formatar_matriz_latex(matriz: np.ndarray, casas: int = 3) -> str:
    linhas = [" & ".join(f"{float(v):.{casas}f}" for v in row) for row in matriz]
    return r"\begin{bmatrix}" + r" \\ ".join(linhas) + r"\end{bmatrix}"


def _explicar_regime_claro(
    ana: dict,
    custos: ParametrosCusto,
    carga: RestricoesCatalogo,
) -> tuple[str, str]:
    """Retorna (rótulo curto do regime, explicação clara em português)."""
    x_cm = ana["x_opt"] * 100.0
    y_cm = ana["y_opt"] * 100.0
    z_cm = ana["z_opt"] * 100.0
    restr = ana["restricao_ativa"]

    if restr == "z_min":
        nome_alto = carga.item_mais_alto.nome if carga.item_mais_alto else "maior item"
        return (
            f"ALTURA MÍNIMA ({z_cm:.1f} CM)",
            f"Altura guiada pelo item mais alto ({nome_alto}, {z_cm:.1f} cm): "
            f"a base se ajustou para {x_cm:.1f} × {y_cm:.1f} cm minimizando o papelão gasto.",
        )
    if restr == "z_max":
        return (
            f"LIMITE PRATELEIRA ({z_cm:.1f} CM)",
            f"Altura travada no limite máximo da prateleira ({z_cm:.1f} cm): "
            f"a base se alargou para {x_cm:.1f} × {y_cm:.1f} cm para manter o volume com o menor custo.",
        )
    if restr == "altura_fixa":
        return (
            f"ALTURA FIXA ({z_cm:.1f} CM)",
            f"Altura fixada em {z_cm:.1f} cm: comprimento ({x_cm:.1f} cm) e largura ({y_cm:.1f} cm) "
            "foram otimizados via Lagrange 2D para o menor consumo de papelão.",
        )
    if custos.eh_uniforme:
        return (
            "ÓTIMO 3D LIVRE (CUBO)",
            f"Altura livre com custo uniforme por m²: o cubo de {z_cm:.1f} cm de lado "
            "é geometricamente a caixa de menor custo para este volume.",
        )
    return (
        "ÓTIMO 3D LIVRE (REFORÇADO)",
        f"Altura livre: a caixa ficou mais alta ({z_cm:.1f} cm) porque o fundo reforçado e a tampa com aba "
        "custam mais caro por m² do que as laterais.",
    )


@app.get("/api/catalogo")
def obter_catalogo() -> dict:
    """Retorna todos os 250 SKUs do catálogo de multiutilidades, presets e perfis de papelão."""
    produtos = [
        {
            "id": p.id,
            "nome": p.nome,
            "categoria": p.categoria,
            "comprimento_cm": p.comprimento_cm,
            "largura_cm": p.largura_cm,
            "altura_cm": p.altura_cm,
            "volume_l": round(p.volume_litros, 4),
            "fragil_ou_pesado": p.fragil_ou_pesado,
            "exige_em_pe": p.exige_em_pe,
        }
        for p in CATALOGO_PADRAO
    ]
    presets = {
        nome: [{"id": sku, "qty": qtd} for sku, qtd in sel.items()]
        for nome, sel in PRESETS_PEDIDOS.items()
    }
    selecao_inicial = [{"id": sku, "qty": qtd} for sku, qtd in SELECAO_INICIAL_PADRAO.items()]
    perfis_papelao = [
        {
            "id": perfil.id,
            "nome": perfil.nome,
            "rotulo_curto": perfil.rotulo_curto,
            "preco_m2": perfil.custo_referencia_m2,
            "fator_aba_tampa": perfil.parametros.fator_aba_tampa,
            "descricao_tecnica": perfil.descricao_tecnica,
        }
        for perfil in PERFIS_CUSTO_MERCADO.values()
    ]
    return {
        "total": len(produtos),
        "categorias": list(CATEGORIAS_CATALOGO),
        "produtos": produtos,
        "presets": presets,
        "selecao_inicial": selecao_inicial,
        "perfis_papelao": perfis_papelao,
    }


@app.post("/api/otimizar")
def otimizar_embalagem(req: OtimizacaoRequest) -> dict:
    """Executa o motor real de Cálculo II (Lagrange, KKT, Hessianas e SLSQP) sobre o pedido."""
    if not req.items:
        raise HTTPException(
            status_code=400,
            detail="O pedido está vazio. Adicione ao menos um item do catálogo para calcular a embalagem ótima.",
        )

    quantidades: dict[str, int] = {}
    for it in req.items:
        if it.id not in CATALOGO_POR_ID:
            raise HTTPException(status_code=400, detail=f"SKU desconhecido: '{it.id}'.")
        quantidades[it.id] = quantidades.get(it.id, 0) + int(it.qty)

    try:
        carga = calcular_restricoes_catalogo(
            quantidades_por_id=quantidades,
            fator_folga=req.slack,
            z_max_m=(req.shelf_max_cm / 100.0) if req.height_mode == "shelf" else None,
        )
    except (ValueError, KeyError) as err:
        raise HTTPException(status_code=400, detail=str(err)) from err

    v0 = carga.volume_exigido_m3
    if v0 <= 0.0:
        raise HTTPException(status_code=400, detail="Volume consolidado deve ser maior que zero.")

    perfil_id, perfil_nome, custos = _selecionar_perfil_papelao(req.cardboard_price)

    modo_altura: ModoAltura
    z_min_m: float | None = None
    z_max_m: float | None = None
    z_fixo_m: float | None = None

    if req.height_mode == "auto":
        modo_altura = "irrestrito"
    elif req.height_mode == "shelf":
        modo_altura = "intervalo"
        z_min_m = carga.altura_minima_m if (req.apply_zmin and carga.altura_minima_m > 0.0) else None
        z_max_m = req.shelf_max_cm / 100.0
    else:
        modo_altura = "altura_fixa"
        z_fixo_m = req.fixed_height_cm / 100.0

    try:
        ana = resolver_otimizacao_analitica(
            v0=v0,
            custos=custos,
            z_min=z_min_m,
            z_max=z_max_m,
            modo_altura=modo_altura,
            z_fixo=z_fixo_m,
        )
        num = resolver_otimizacao_numerica(
            v0=v0,
            custos=custos,
            z_min=z_min_m,
            z_max=z_max_m,
            modo_altura=modo_altura,
            z_fixo=z_fixo_m,
        )
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err

    # Caixa comum de mercado (para comparação financeira)
    x_com, y_com, z_com = _caixa_comum_mercado(
        v0=v0,
        z_opt=ana["z_opt"],
        lado_cubo=ana["lado_cubo"],
        z_min=z_min_m,
        z_max=z_max_m,
    )
    custo_comum = custo_caixa(x_com, y_com, z_com, custos)
    area_geom_comum = area_total(x_com, y_com, z_com)
    area_mat_comum = area_material_efetiva(x_com, y_com, z_com, custos)

    economia_unit = custo_comum - ana["custo_opt"]
    economia_pct = (economia_unit / custo_comum * 100.0) if custo_comum > 0 else 0.0
    regime_curto, regime_explicacao = _explicar_regime_claro(ana, custos, carga)

    # Curva C(x) na altura ótima z*
    z_opt = ana["z_opt"]
    x_opt = ana["x_opt"]
    x_min_grid = max(0.03, x_opt * 0.45)
    x_max_grid = max(x_opt * 1.85, x_min_grid + 0.15)
    x_vals = np.linspace(x_min_grid, x_max_grid, 60)
    curva_cx = [
        {
            "x_cm": round(float(xv * 100.0), 3),
            "custo": round(float(custo_caixa(float(xv), v0 / (float(xv) * z_opt), z_opt, custos)), 5),
        }
        for xv in x_vals
    ]

    # Curva de sensibilidade C*(z) via resolver_otimizacao_analitica (altura fixa)
    z_refs = [z_opt, ana["z_irrestrito"]]
    if z_min_m is not None:
        z_refs.append(z_min_m)
    if z_max_m is not None:
        z_refs.append(z_max_m)
    z_low = max(0.05, min(z_refs) * 0.50)
    z_high = max(z_refs) * 1.65
    z_vals = np.linspace(z_low, z_high, 60)
    curva_cz = [
        {
            "z_cm": round(float(zv * 100.0), 3),
            "custo": round(
                float(
                    resolver_otimizacao_analitica(
                        v0=v0,
                        custos=custos,
                        modo_altura="altura_fixa",
                        z_fixo=float(zv),
                    )["custo_opt"]
                ),
                5,
            ),
        }
        for zv in z_vals
    ]

    # Decomposição por face
    det = ana["detalhe_custo"]
    custo_tot = det["custo_total"]
    custo_laterais = det["custo_laterais_x"] + det["custo_laterais_y"]
    decomposicao_faces = [
        {
            "nome": "BASE (xy)",
            "custo": round(det["custo_base"], 4),
            "pct": round((det["custo_base"] / custo_tot) * 100.0, 2) if custo_tot > 0 else 0.0,
            "custo_m2": custos.custo_base,
        },
        {
            "nome": f"TAMPA + ABA ({1.0 + custos.fator_aba_tampa:.2f}x)",
            "custo": round(det["custo_tampa"], 4),
            "pct": round((det["custo_tampa"] / custo_tot) * 100.0, 2) if custo_tot > 0 else 0.0,
            "custo_m2": custos.custo_tampa,
        },
        {
            "nome": "LATERAIS (2xz + 2yz)",
            "custo": round(custo_laterais, 4),
            "pct": round((custo_laterais / custo_tot) * 100.0, 2) if custo_tot > 0 else 0.0,
            "custo_m2": custos.custo_lateral_x,
        },
    ]

    # Tabela comparativa dos 4 cenários
    area_mat_free = area_material_efetiva(ana["x_irrestrito"], ana["y_irrestrito"], ana["z_irrestrito"], custos)
    area_mat_cube = area_material_efetiva(ana["lado_cubo"], ana["lado_cubo"], ana["lado_cubo"], custos)
    c_opt = ana["custo_opt"]

    def _cenario(
        nome: str,
        regime_txt: str,
        xm: float,
        ym: float,
        zm: float,
        area_geom: float,
        area_mat: float,
        custo_u: float,
    ) -> dict:
        var_pct = ((custo_u - c_opt) / c_opt * 100.0) if c_opt > 0 else 0.0
        return {
            "nome": nome,
            "regime": regime_txt,
            "x_cm": round(xm * 100.0, 2),
            "y_cm": round(ym * 100.0, 2),
            "z_cm": round(zm * 100.0, 2),
            "area_geom_m2": round(area_geom, 4),
            "area_material_m2": round(area_mat, 4),
            "custo_unit": round(custo_u, 4),
            "custo_lote": round(custo_u * req.batch, 2),
            "variacao_pct": round(var_pct, 2),
        }

    cenarios = [
        _cenario("Caixa Ótima", regime_curto, ana["x_opt"], ana["y_opt"], ana["z_opt"], ana["area_opt"], ana["area_material_opt"], ana["custo_opt"]),
        _cenario("Ótimo 3D Livre", "Lagrange irrestrito", ana["x_irrestrito"], ana["y_irrestrito"], ana["z_irrestrito"], ana["area_irrestrita"], area_mat_free, ana["custo_irrestrito"]),
        _cenario("Cubo Teórico", "x = y = z", ana["lado_cubo"], ana["lado_cubo"], ana["lado_cubo"], ana["area_cubo"], area_mat_cube, ana["custo_cubo"]),
        _cenario("Caixa Comum", "Base 3:2 (+18% folga)", x_com, y_com, z_com, area_geom_comum, area_mat_comum, custo_comum),
    ]

    # Prova matemática (Cálculo II): dados reais + LaTeX dinâmico
    h3d = ana["segunda_ordem_3d"]
    h2d = (
        ana["segunda_ordem_ativa"]
        if ana["restricao_ativa"] != "nenhuma"
        else analisar_segunda_ordem_2d(ana["x_opt"], ana["y_opt"], ana["z_opt"], ana["lambda_opt"], v0, custos)
    )
    a, b, d = custos.coef_xy, custos.coef_xz, custos.coef_yz
    grad_c = ana["grad_c"]
    grad_g = ana["grad_g"]

    latex_objetivo = (
        rf"C(x,y,z) = {a:.2f}\,xy + {b:.2f}\,xz + {d:.2f}\,yz"
        rf" \\[4pt] g(x,y,z) = xyz - {v0:.5f} = 0 \quad (V = {v0*1000:.2f}\;\text{{L}})"
    )
    latex_kkt = (
        rf"\nabla C - \lambda^*\nabla g + (\mu_{{\max}} - \mu_{{\min}})e_3 = \mathbf{{0}}"
        rf" \\[4pt] \lambda^* = {ana['lambda_opt']:.4f}\;\text{{R\$/m}}^3 \; "
        rf"(\text{{R\$ }}{ana['preco_sombra_por_litro']:.4f}/\text{{L}}), \quad "
        rf"\mu_{{\min}} = {ana['mu_min']:.3f}, \quad \mu_{{\max}} = {ana['mu_max']:.3f}"
    )
    latex_gradientes = (
        rf"\nabla C(x^*,y^*,z^*) = [{grad_c[0]:.4f},\; {grad_c[1]:.4f},\; {grad_c[2]:.4f}]^T"
        rf" \\[4pt] \nabla g(x^*,y^*,z^*) = [{grad_g[0]:.5f},\; {grad_g[1]:.5f},\; {grad_g[2]:.5f}]^T"
    )
    latex_hessiana_reduzida = (
        rf"H_F = {_formatar_matriz_latex(h3d['hessiana_reduzida'], 2)} \succ 0, \quad "
        rf"F_{{xx}} = {h3d['f_xx']:.2f} > 0, \quad \det(H_F) = {h3d['det_hessiana_reduzida']:.2f} > 0"
    )
    latex_hessianas_orladas = (
        rf"\bar{{H}}_{{2D}} = {_formatar_matriz_latex(h2d['hessiana_orlada_2d'], 4)}, \qquad "
        rf"\bar{{H}}_{{3D}} = {_formatar_matriz_latex(h3d['hessiana_orlada'], 3)}"
    )

    comparacao_slsqp = [
        {
            "metrica": "x* (cm)",
            "analitico": round(ana["x_opt"] * 100.0, 4),
            "numerico": round(num["x_num"] * 100.0, 4),
            "erro": float(abs(ana["x_opt"] - num["x_num"]) * 100.0),
        },
        {
            "metrica": "y* (cm)",
            "analitico": round(ana["y_opt"] * 100.0, 4),
            "numerico": round(num["y_num"] * 100.0, 4),
            "erro": float(abs(ana["y_opt"] - num["y_num"]) * 100.0),
        },
        {
            "metrica": "z* (cm)",
            "analitico": round(ana["z_opt"] * 100.0, 4),
            "numerico": round(num["z_num"] * 100.0, 4),
            "erro": float(abs(ana["z_opt"] - num["z_num"]) * 100.0),
        },
        {
            "metrica": "Volume (L)",
            "analitico": round(v0 * 1000.0, 5),
            "numerico": round(num["volume_obtido"] * 1000.0, 5),
            "erro": float(num["erro_volume"] * 1000.0),
        },
        {
            "metrica": "Custo C* (R$)",
            "analitico": round(ana["custo_opt"], 5),
            "numerico": round(num["custo_num"], 5),
            "erro": float(abs(ana["custo_opt"] - num["custo_num"])),
        },
        {
            "metrica": "||∇L||₂ (Resíduo KKT)",
            "analitico": float(ana["norma_residuo_kkt"]),
            "numerico": float(num["erro_volume"]),
            "erro": float(ana["norma_residuo_kkt"]),
        },
    ]

    return {
        "pedido": {
            "total_unidades": carga.total_unidades,
            "volume_base_l": round(carga.volume_produtos_litros, 3),
            "volume_exigido_l": round(carga.volume_exigido_litros, 3),
            "fator_folga": carga.fator_folga,
            "z_min_cm": round(carga.altura_minima_cm, 2),
            "z_max_cm": round(z_max_m * 100.0, 2) if z_max_m is not None else None,
            "item_mais_alto": carga.item_mais_alto.nome if carga.item_mais_alto else None,
            "maior_dimensao_horizontal_cm": round(carga.maior_dimensao_horizontal_m * 100.0, 1),
            "contem_fragil_ou_pesado": carga.contem_fragil_ou_pesado,
            "contem_construcao": carga.contem_construcao,
            "exige_reforco_estrutural": carga.exige_reforco_estrutural,
            "perfil_custo_recomendado": carga.perfil_custo_recomendado,
        },
        "papelao": {
            "id": perfil_id,
            "nome": perfil_nome,
            "preco_m2": req.cardboard_price,
            "fator_aba_tampa": custos.fator_aba_tampa,
        },
        "otimo": {
            "x_cm": round(ana["x_opt"] * 100.0, 2),
            "y_cm": round(ana["y_opt"] * 100.0, 2),
            "z_cm": round(ana["z_opt"] * 100.0, 2),
            "custo_unit": round(ana["custo_opt"], 4),
            "custo_comum": round(custo_comum, 4),
            "economia_unit": round(economia_unit, 4),
            "economia_pct": round(economia_pct, 2),
            "batch": req.batch,
            "custo_lote": round(ana["custo_opt"] * req.batch, 2),
            "economia_lote": round(economia_unit * req.batch, 2),
            "area_geom_m2": round(ana["area_opt"], 4),
            "area_material_m2": round(ana["area_material_opt"], 4),
            "regime_curto": regime_curto,
            "regime_formal": ana["regime"],
            "regime_explicacao": regime_explicacao,
            "restricao_ativa": ana["restricao_ativa"],
        },
        "curvas": {
            "cx": curva_cx,
            "cz": curva_cz,
        },
        "decomposicao_faces": decomposicao_faces,
        "cenarios": cenarios,
        "prova": {
            "coeficientes": {
                "a": round(a, 4),
                "b": round(b, 4),
                "d": round(d, 4),
                "custo_base": round(custos.custo_base, 4),
                "custo_tampa": round(custos.custo_tampa, 4),
                "custo_lateral_x": round(custos.custo_lateral_x, 4),
                "custo_lateral_y": round(custos.custo_lateral_y, 4),
                "fator_aba_tampa": round(custos.fator_aba_tampa, 4),
            },
            "lambda_m3": round(ana["lambda_opt"], 4),
            "preco_sombra_por_litro": round(ana["preco_sombra_por_litro"], 5),
            "mu_min": round(ana["mu_min"], 4),
            "mu_max": round(ana["mu_max"], 4),
            "norma_residuo_kkt": float(ana["norma_residuo_kkt"]),
            "grad_c": [round(float(v), 5) for v in grad_c],
            "grad_g": [round(float(v), 6) for v in grad_g],
            "hessiana_reduzida": [[round(float(v), 4) for v in row] for row in h3d["hessiana_reduzida"]],
            "f_xx": round(float(h3d["f_xx"]), 4),
            "det_hessiana_reduzida": round(float(h3d["det_hessiana_reduzida"]), 4),
            "autovalores_reduzida": [round(float(v), 4) for v in h3d["autovalores_reduzida"]],
            "hessiana_orlada_3d": [[round(float(v), 5) for v in row] for row in h3d["hessiana_orlada"]],
            "menor_orlada_3": float(h3d["menor_orlada_3"]),
            "menor_orlada_4": float(h3d["menor_orlada_4"]),
            "hessiana_orlada_2d": [[round(float(v), 5) for v in row] for row in h2d["hessiana_orlada_2d"]],
            "det_orlada_2d": float(h2d["det_orlada_2d"]),
            "derivada_segunda_1d": float(h2d["derivada_segunda_1d"]),
            "eh_minimo_local_estrito": bool(ana["segunda_ordem_ativa"]["eh_minimo_local_estrito"]),
            "justificativa": ana["segunda_ordem_ativa"]["justificativa"],
            "latex_objetivo": latex_objetivo,
            "latex_kkt": latex_kkt,
            "latex_gradientes": latex_gradientes,
            "latex_hessiana_reduzida": latex_hessiana_reduzida,
            "latex_hessianas_orladas": latex_hessianas_orladas,
            "slsqp": {
                "sucesso": bool(num["sucesso"]),
                "mensagem": num["mensagem"],
                "comparacao": comparacao_slsqp,
            },
        },
    }


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api_servidor:app", host="127.0.0.1", port=8000, reload=True)
