"""Modelo matemático e numérico para otimização de embalagens (Cálculo II).

Implementa:
- Função objetivo de custo uniforme e custo diferenciado por face/região (base, tampa com aba, laterais).
- Método dos Multiplicadores de Lagrange (3D completo e 2D com altura fixa/ativa x*y*h = V).
- Condições de Karush-Kuhn-Tucker (KKT) para restrições de altura z_min <= z <= z_max.
- Verificação de mínimo local estrito via Hessiana reduzida e Hessiana orlada (Bordered Hessian).
- Validação numérica via scipy.optimize.minimize (SLSQP).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

ModoAltura = Literal["intervalo", "altura_fixa", "irrestrito"]


@dataclass(frozen=True)
class ParametrosCusto:
    """
    Parametrização de custo da caixa fechada:
        C(x, y, z) = c_xy * x*y + c_xz * x*z + c_yz * y*z

    Onde:
        - c_xy = custo_base + custo_tampa * (1 + fator_aba_tampa)
        - c_xz = 2 * custo_lateral_x   (frente e fundo)
        - c_yz = 2 * custo_lateral_y   (esquerda e direita)
    """

    custo_base: float
    custo_tampa: float
    custo_lateral_x: float
    custo_lateral_y: float
    fator_aba_tampa: float = 0.0
    modo: Literal["uniforme", "diferenciado"] = "uniforme"

    def __post_init__(self) -> None:
        if self.custo_base <= 0 or self.custo_tampa <= 0:
            raise ValueError("Os custos da base e da tampa devem ser positivos.")
        if self.custo_lateral_x <= 0 or self.custo_lateral_y <= 0:
            raise ValueError("Os custos das faces laterais devem ser positivos.")
        if self.fator_aba_tampa < 0:
            raise ValueError("O fator de aba da tampa não pode ser negativo.")

    @classmethod
    def uniforme(cls, custo_m2: float) -> ParametrosCusto:
        """Caso clássico com custo uniforme por m² em todas as 6 faces."""
        return cls(
            custo_base=custo_m2,
            custo_tampa=custo_m2,
            custo_lateral_x=custo_m2,
            custo_lateral_y=custo_m2,
            fator_aba_tampa=0.0,
            modo="uniforme",
        )

    @classmethod
    def diferenciado(
        cls,
        custo_base: float,
        custo_tampa: float,
        custo_lateral_x: float,
        custo_lateral_y: float | None = None,
        fator_aba_tampa: float = 0.0,
    ) -> ParametrosCusto:
        """Caso com custo diferenciado por região/face e fator de aba opcional na tampa."""
        lat_y = custo_lateral_x if custo_lateral_y is None else custo_lateral_y
        return cls(
            custo_base=custo_base,
            custo_tampa=custo_tampa,
            custo_lateral_x=custo_lateral_x,
            custo_lateral_y=lat_y,
            fator_aba_tampa=fator_aba_tampa,
            modo="diferenciado",
        )

    @property
    def coef_xy(self) -> float:
        """Coeficiente 'a' associado à área horizontal x*y (base + tampa com aba)."""
        return self.custo_base + self.custo_tampa * (1.0 + self.fator_aba_tampa)

    @property
    def coef_xz(self) -> float:
        """Coeficiente 'b' associado à área lateral x*z (duas faces)."""
        return 2.0 * self.custo_lateral_x

    @property
    def coef_yz(self) -> float:
        """Coeficiente 'd' associado à área lateral y*z (duas faces)."""
        return 2.0 * self.custo_lateral_y

    @property
    def eh_uniforme(self) -> bool:
        return bool(
            np.isclose(self.coef_xy, self.coef_xz)
            and np.isclose(self.coef_xz, self.coef_yz)
            and np.isclose(self.fator_aba_tampa, 0.0)
        )

    @property
    def eh_lateral_simetrico(self) -> bool:
        return bool(np.isclose(self.coef_xz, self.coef_yz))


def area_total(x: float, y: float, z: float) -> float:
    """Área superficial geométrica (m²) de uma caixa fechada de dimensões x, y, z."""
    return 2.0 * (x * y + x * z + y * z)


def area_material_efetiva(x: float, y: float, z: float, custos: ParametrosCusto) -> float:
    """Área total de material consumido (m²), incluindo eventual aba extra na tampa."""
    return (2.0 + custos.fator_aba_tampa) * (x * y) + 2.0 * (x * z + y * z)


def custo_caixa(x: float, y: float, z: float, custos: ParametrosCusto) -> float:
    """Custo total C(x, y, z) = a*x*y + b*x*z + d*y*z."""
    return custos.coef_xy * (x * y) + custos.coef_xz * (x * z) + custos.coef_yz * (y * z)


def decompor_custo(x: float, y: float, z: float, custos: ParametrosCusto) -> dict[str, float]:
    """Detalha o custo e a área por região da caixa."""
    area_xy = x * y
    area_xz = 2.0 * x * z
    area_yz = 2.0 * y * z
    custo_base = custos.custo_base * area_xy
    custo_tampa = custos.custo_tampa * (1.0 + custos.fator_aba_tampa) * area_xy
    custo_laterais_x = custos.custo_lateral_x * area_xz
    custo_laterais_y = custos.custo_lateral_y * area_yz
    return {
        "area_geometrica": area_total(x, y, z),
        "area_material": area_material_efetiva(x, y, z, custos),
        "custo_base": custo_base,
        "custo_tampa": custo_tampa,
        "custo_laterais_x": custo_laterais_x,
        "custo_laterais_y": custo_laterais_y,
        "custo_total": custo_base + custo_tampa + custo_laterais_x + custo_laterais_y,
    }


def gradiente_custo(x: float, y: float, z: float, custos: ParametrosCusto) -> np.ndarray:
    """Gradiente de C(x, y, z): [a*y + b*z, a*x + d*z, b*x + d*y]."""
    a, b, d = custos.coef_xy, custos.coef_xz, custos.coef_yz
    return np.array([a * y + b * z, a * x + d * z, b * x + d * y], dtype=float)


def gradiente_volume(x: float, y: float, z: float) -> np.ndarray:
    """Gradiente da restrição g(x, y, z) = x*y*z - V: [y*z, x*z, x*y]."""
    return np.array([y * z, x * z, x * y], dtype=float)


def hessiana_reduzida_geral_xy(
    x: float,
    y: float,
    v0: float,
    custos: ParametrosCusto,
) -> np.ndarray:
    """
    Hessiana da função reduzida F(x, y) = C(x, y, V/(x*y)) = a*x*y + b*V/y + d*V/x.
    Permite classificar o ponto crítico irrestrito em z via critério de Sylvester.
    """
    a, b, d = custos.coef_xy, custos.coef_xz, custos.coef_yz
    f_xx = 2.0 * d * v0 / (x**3)
    f_yy = 2.0 * b * v0 / (y**3)
    f_xy = a
    return np.array([[f_xx, f_xy], [f_xy, f_yy]], dtype=float)


def hessiana_orlada_3d(
    x: float,
    y: float,
    z: float,
    lam: float,
    custos: ParametrosCusto,
) -> np.ndarray:
    """
    Hessiana Orlada (4x4) do Lagrangiano L(x, y, z, lambda) = C(x,y,z) - lambda*(x*y*z - V):
        [[ 0,   g_x,     g_y,     g_z    ],
         [ g_x, L_xx,    L_xy,    L_xz   ],
         [ g_y, L_xy,    L_yy,    L_yz   ],
         [ g_z, L_xz,    L_yz,    L_zz   ]]
    """
    a, b, d = custos.coef_xy, custos.coef_xz, custos.coef_yz
    g_x, g_y, g_z = gradiente_volume(x, y, z)
    l_xy = a - lam * z
    l_xz = b - lam * y
    l_yz = d - lam * x
    return np.array(
        [
            [0.0, g_x, g_y, g_z],
            [g_x, 0.0, l_xy, l_xz],
            [g_y, l_xy, 0.0, l_yz],
            [g_z, l_xz, l_yz, 0.0],
        ],
        dtype=float,
    )


def hessiana_orlada_2d(
    x: float,
    y: float,
    h: float,
    lam2: float,
    custos: ParametrosCusto,
) -> np.ndarray:
    """
    Hessiana Orlada (3x3) para o problema com altura fixa/ativa z = h e restrição g2(x,y) = x*y*h - V = 0:
        [[ 0,   y*h,           x*h          ],
         [ y*h, 0,             a - lam2 * h ],
         [ x*h, a - lam2 * h,  0            ]]
    """
    a = custos.coef_xy
    g_x = y * h
    g_y = x * h
    l_xy = a - lam2 * h
    return np.array(
        [
            [0.0, g_x, g_y],
            [g_x, 0.0, l_xy],
            [g_y, l_xy, 0.0],
        ],
        dtype=float,
    )


def derivada_segunda_1d(x: float, v0: float, custos: ParametrosCusto) -> float:
    """
    Segunda derivada de phi(x) = C(x, V/(h*x), h) = a*V/h + b*h*x + d*V/x:
        phi''(x) = 2*d*V / x^3 > 0 para todo x > 0.
    """
    return 2.0 * custos.coef_yz * v0 / (x**3)


def analisar_segunda_ordem_3d(
    x: float,
    y: float,
    z: float,
    lam: float,
    v0: float,
    custos: ParametrosCusto,
) -> dict:
    """Avalia Hessiana reduzida e Hessiana orlada 3D no ponto crítico de Lagrange."""
    h_red = hessiana_reduzida_geral_xy(x, y, v0, custos)
    f_xx = float(h_red[0, 0])
    det_red = float(np.linalg.det(h_red))
    autovalores = np.linalg.eigvalsh(h_red)

    h_orl = hessiana_orlada_3d(x, y, z, lam, custos)
    menor_3 = float(np.linalg.det(h_orl[:3, :3]))
    menor_4 = float(np.linalg.det(h_orl))

    # Para n=3 variáveis e m=1 restrição, mínimo local estrito exige |H_3| < 0 e |H_4| < 0
    criterio_orlada = menor_3 < 0.0 and menor_4 < 0.0
    criterio_reduzida = f_xx > 0.0 and det_red > 0.0
    eh_minimo = bool(criterio_orlada and criterio_reduzida)

    return {
        "dimensao_problema": "3D",
        "hessiana_reduzida": h_red,
        "f_xx": f_xx,
        "det_hessiana_reduzida": det_red,
        "autovalores_reduzida": autovalores,
        "hessiana_orlada": h_orl,
        "menor_orlada_3": menor_3,
        "menor_orlada_4": menor_4,
        "criterio_orlada_ok": criterio_orlada,
        "criterio_reduzida_ok": criterio_reduzida,
        "eh_minimo_local_estrito": eh_minimo,
        "justificativa": (
            "Mínimo local estrito confirmado: Hessiana reduzida definida positiva "
            "(F_xx > 0 e det(H_F) > 0) e menores principais líderes da Hessiana orlada "
            "estritamente negativos (|H̄₃| < 0 e |H̄₄| < 0, sinal (-1)^m para m = 1)."
            if eh_minimo
            else "Condição suficiente de mínimo local estrito não satisfeita."
        ),
    }


def analisar_segunda_ordem_2d(
    x: float,
    y: float,
    h: float,
    lam2: float,
    v0: float,
    custos: ParametrosCusto,
) -> dict:
    """Avalia Hessiana orlada 2D (3x3) e derivada segunda 1D na fronteira z = h."""
    h_orl = hessiana_orlada_2d(x, y, h, lam2, custos)
    det_orl = float(np.linalg.det(h_orl))
    phi_xx = float(derivada_segunda_1d(x, v0, custos))

    # Para n=2 variáveis e m=1 restrição, mínimo local estrito exige det(H_bar_2D) < 0 e phi''(x) > 0
    eh_minimo = bool(det_orl < 0.0 and phi_xx > 0.0)
    return {
        "dimensao_problema": "2D",
        "hessiana_orlada_2d": h_orl,
        "det_orlada_2d": det_orl,
        "derivada_segunda_1d": phi_xx,
        "eh_minimo_local_estrito": eh_minimo,
        "justificativa": (
            "Mínimo global único na fronteira z = h confirmado: det(H̄₂D) < 0 "
            "e φ''(x) = 2·d·V/x³ > 0 para todo x > 0 (função estritamente convexa)."
            if eh_minimo
            else "Condição suficiente de mínimo não satisfeita na fronteira."
        ),
    }


def resolver_otimizacao_analitica(
    v0: float,
    custos: ParametrosCusto,
    z_min: float | None = None,
    z_max: float | None = None,
    modo_altura: ModoAltura = "intervalo",
    z_fixo: float | None = None,
) -> dict:
    """
    Resolve analiticamente a minimização de C(x, y, z) = a*x*y + b*x*z + d*y*z
    sujeita a x*y*z = V e às restrições de altura escolhidas.
    """
    if v0 <= 0.0:
        raise ValueError("O volume exigido V deve ser estritamente positivo.")
    if z_min is not None and z_min < 0.0:
        raise ValueError("A altura mínima z_min não pode ser negativa.")
    if z_max is not None and z_max <= 0.0:
        raise ValueError("A altura máxima z_max deve ser positiva.")

    z_min_eff = z_min if (z_min is not None and z_min > 0.0) else None
    z_max_eff = z_max

    if modo_altura == "intervalo" and z_min_eff is not None and z_max_eff is not None:
        if z_min_eff > z_max_eff + 1e-9:
            raise ValueError(
                f"Problema inviável: altura mínima dos produtos ({z_min_eff * 100:.1f} cm) "
                f"excede a altura máxima permitida ({z_max_eff * 100:.1f} cm)."
            )

    a, b, d = custos.coef_xy, custos.coef_xz, custos.coef_yz

    # 1. Ponto crítico irrestrito 3D via Multiplicadores de Lagrange:
    #    x/d = y/b = z/a = k, com k = (V / (a*b*d))^(1/3)
    k = (v0 / (a * b * d)) ** (1.0 / 3.0)
    x_irr = d * k
    y_irr = b * k
    z_irr = a * k
    lam_irr = 2.0 / k
    custo_irr = custo_caixa(x_irr, y_irr, z_irr, custos)
    area_irr = area_total(x_irr, y_irr, z_irr)
    lado_cubo = v0 ** (1.0 / 3.0)
    custo_cubo = custo_caixa(lado_cubo, lado_cubo, lado_cubo, custos)

    # 2. Seleção do regime ótimo (Lagrange 3D ou KKT/2D na fronteira z = h)
    mu_min = 0.0
    mu_max = 0.0
    restricao_ativa: Literal["nenhuma", "z_min", "z_max", "altura_fixa"] = "nenhuma"

    if modo_altura == "irrestrito":
        x_opt, y_opt, z_opt = x_irr, y_irr, z_irr
        lam_opt = lam_irr
        regime = (
            "Lagrange 3D irrestrito em z (cubo ótimo)"
            if custos.eh_uniforme
            else "Lagrange 3D irrestrito em z (paralelepípedo não-cúbico)"
        )
    elif modo_altura == "altura_fixa":
        h = z_fixo if z_fixo is not None else z_min_eff
        if h is None or h <= 0.0:
            raise ValueError("Informe uma altura fixa z > 0 para o modo 'altura_fixa'.")
        z_opt = h
        x_opt = float(np.sqrt(d * v0 / (b * h)))
        y_opt = float(np.sqrt(b * v0 / (d * h)))
        lam_opt = a / h + float(np.sqrt(b * d * h / v0))
        restricao_ativa = "altura_fixa"
        forma_base = "base quadrada" if custos.eh_lateral_simetrico else "base retangular"
        regime = f"Altura fixada em z = {h * 100:.1f} cm (Lagrange 2D, {forma_base})"
    else:
        # Modo "intervalo": z_min <= z <= z_max
        if z_min_eff is not None and z_irr < z_min_eff:
            z_opt = z_min_eff
            x_opt = float(np.sqrt(d * v0 / (b * z_opt)))
            y_opt = float(np.sqrt(b * v0 / (d * z_opt)))
            lam_opt = a / z_opt + float(np.sqrt(b * d * z_opt / v0))
            mu_min = (b * x_opt + d * y_opt) - lam_opt * (x_opt * y_opt)
            restricao_ativa = "z_min"
            forma_base = "base quadrada" if custos.eh_lateral_simetrico else "base retangular"
            regime = f"Restrição de altura mínima ativa (z = z_min = {z_opt * 100:.1f} cm, {forma_base})"
        elif z_max_eff is not None and z_irr > z_max_eff:
            z_opt = z_max_eff
            x_opt = float(np.sqrt(d * v0 / (b * z_opt)))
            y_opt = float(np.sqrt(b * v0 / (d * z_opt)))
            lam_opt = a / z_opt + float(np.sqrt(b * d * z_opt / v0))
            mu_max = lam_opt * (x_opt * y_opt) - (b * x_opt + d * y_opt)
            restricao_ativa = "z_max"
            forma_base = "base quadrada" if custos.eh_lateral_simetrico else "base retangular"
            regime = f"Restrição de altura máxima ativa (z = z_max = {z_opt * 100:.1f} cm, {forma_base})"
        else:
            x_opt, y_opt, z_opt = x_irr, y_irr, z_irr
            lam_opt = lam_irr
            restricao_ativa = "nenhuma"
            regime = (
                "Restrições de altura inativas (cubo viável)"
                if custos.eh_uniforme
                else "Restrições de altura inativas (ótimo 3D não-cúbico viável)"
            )

    custo_opt = custo_caixa(x_opt, y_opt, z_opt, custos)
    area_opt = area_total(x_opt, y_opt, z_opt)
    detalhe_custo = decompor_custo(x_opt, y_opt, z_opt, custos)

    # 3. Verificação das condições de 1ª ordem (gradiente / KKT)
    grad_c = gradiente_custo(x_opt, y_opt, z_opt, custos)
    grad_g = gradiente_volume(x_opt, y_opt, z_opt)
    if restricao_ativa == "altura_fixa":
        # No problema 2D com z = h fixo, a condição de Lagrange aplica-se a (x, y)
        residuo_kkt_vec = np.array(
            [grad_c[0] - lam_opt * grad_g[0], grad_c[1] - lam_opt * grad_g[1], 0.0],
            dtype=float,
        )
    else:
        # KKT em R³: grad C - lam * grad g + mu_max * e_3 - mu_min * e_3 = 0
        residuo_kkt_vec = grad_c - lam_opt * grad_g + np.array([0.0, 0.0, mu_max - mu_min])
    norma_residuo_kkt = float(np.linalg.norm(residuo_kkt_vec))

    # 4. Análise de 2ª ordem (Hessiana reduzida + Hessiana orlada)
    segunda_ordem_3d_irrestrita = analisar_segunda_ordem_3d(x_irr, y_irr, z_irr, lam_irr, v0, custos)
    if restricao_ativa == "nenhuma":
        segunda_ordem_ativa = segunda_ordem_3d_irrestrita
    else:
        segunda_ordem_ativa = analisar_segunda_ordem_2d(x_opt, y_opt, z_opt, lam_opt, v0, custos)

    return {
        "regime": regime,
        "restricao_ativa": restricao_ativa,
        "modo_altura": modo_altura,
        "volume_m3": v0,
        "z_min": z_min_eff,
        "z_max": z_max_eff,
        "custos": custos,
        "lado_cubo": lado_cubo,
        "area_cubo": area_total(lado_cubo, lado_cubo, lado_cubo),
        "custo_cubo": custo_cubo,
        "x_irrestrito": x_irr,
        "y_irrestrito": y_irr,
        "z_irrestrito": z_irr,
        "lambda_irrestrito": lam_irr,
        "area_irrestrita": area_irr,
        "custo_irrestrito": custo_irr,
        "x_opt": x_opt,
        "y_opt": y_opt,
        "z_opt": z_opt,
        "area_opt": area_opt,
        "area_material_opt": detalhe_custo["area_material"],
        "custo_opt": custo_opt,
        "detalhe_custo": detalhe_custo,
        "lambda_opt": lam_opt,
        "preco_sombra_por_litro": lam_opt / 1000.0,
        "mu_min": mu_min,
        "mu_max": mu_max,
        "grad_c": grad_c,
        "grad_g": grad_g,
        "residuo_kkt": residuo_kkt_vec,
        "norma_residuo_kkt": norma_residuo_kkt,
        "segunda_ordem_3d": segunda_ordem_3d_irrestrita,
        "segunda_ordem_ativa": segunda_ordem_ativa,
    }


def resolver_otimizacao_numerica(
    v0: float,
    custos: ParametrosCusto,
    z_min: float | None = None,
    z_max: float | None = None,
    modo_altura: ModoAltura = "intervalo",
    z_fixo: float | None = None,
) -> dict:
    """
    Validação numérica com SLSQP (scipy.optimize.minimize):
    - No modo 'altura_fixa', otimiza (x, y) sujeito a x*y*h = V.
    - Nos demais modos, otimiza (x, y, z) sujeito a x*y*z = V e aos limites de z.
    """
    if v0 <= 0.0:
        raise ValueError("O volume exigido V deve ser estritamente positivo.")

    z_min_eff = z_min if (z_min is not None and z_min > 0.0) else None
    z_max_eff = z_max

    if modo_altura == "intervalo" and z_min_eff is not None and z_max_eff is not None:
        if z_min_eff > z_max_eff + 1e-9:
            raise ValueError(
                f"Problema inviável: z_min ({z_min_eff * 100:.1f} cm) > z_max ({z_max_eff * 100:.1f} cm)."
            )

    escala = v0 ** (1.0 / 3.0)
    lim_inf = max(1e-4, min(0.01, escala * 0.05))
    lim_sup = max(10.0, escala * 30.0)

    if modo_altura == "altura_fixa":
        h = z_fixo if z_fixo is not None else z_min_eff
        if h is None or h <= 0.0:
            raise ValueError("Informe uma altura fixa z > 0 para o modo 'altura_fixa'.")

        def obj_2d(vars_2d: np.ndarray) -> float:
            return custo_caixa(float(vars_2d[0]), float(vars_2d[1]), h, custos)

        base_ini = float(np.sqrt(v0 / h))
        chute_2d = [base_ini * 1.15, base_ini / 1.15]
        limites_2d = [(lim_inf, max(lim_sup, base_ini * 20.0)), (lim_inf, max(lim_sup, base_ini * 20.0))]
        restricoes_2d = [{"type": "eq", "fun": lambda v: v[0] * v[1] * h - v0}]

        res = minimize(
            obj_2d,
            x0=chute_2d,
            method="SLSQP",
            bounds=limites_2d,
            constraints=restricoes_2d,
            options={"ftol": 1e-12, "maxiter": 500},
        )
        x_n, y_n = float(res.x[0]), float(res.x[1])
        z_n = float(h)
    else:
        def obj_3d(vars_3d: np.ndarray) -> float:
            return custo_caixa(float(vars_3d[0]), float(vars_3d[1]), float(vars_3d[2]), custos)

        z_low = lim_inf if (modo_altura == "irrestrito" or z_min_eff is None) else z_min_eff
        z_high = lim_sup if (modo_altura == "irrestrito" or z_max_eff is None) else max(z_low, z_max_eff)

        z_ini = float(np.clip(escala, z_low, z_high))
        xy_ini = float(np.sqrt(v0 / z_ini))
        chute_3d = [xy_ini * 1.1, xy_ini / 1.1, z_ini]

        lim_xy_sup = max(lim_sup, xy_ini * 20.0)
        limites_3d = [(lim_inf, lim_xy_sup), (lim_inf, lim_xy_sup), (z_low, z_high)]
        restricoes_3d = [{"type": "eq", "fun": lambda v: v[0] * v[1] * v[2] - v0}]

        if modo_altura == "intervalo" and z_max_eff is not None:
            restricoes_3d.append({"type": "ineq", "fun": lambda v: z_max_eff - v[2]})
        if modo_altura == "intervalo" and z_min_eff is not None:
            restricoes_3d.append({"type": "ineq", "fun": lambda v: v[2] - z_min_eff})

        res = minimize(
            obj_3d,
            x0=chute_3d,
            method="SLSQP",
            bounds=limites_3d,
            constraints=restricoes_3d,
            options={"ftol": 1e-12, "maxiter": 500},
        )
        x_n, y_n, z_n = float(res.x[0]), float(res.x[1]), float(res.x[2])

    vol_obtido = x_n * y_n * z_n
    return {
        "sucesso": bool(res.success),
        "mensagem": str(res.message),
        "x_num": x_n,
        "y_num": y_n,
        "z_num": z_n,
        "area_num": area_total(x_n, y_n, z_n),
        "area_material_num": area_material_efetiva(x_n, y_n, z_n, custos),
        "custo_num": float(res.fun),
        "volume_obtido": vol_obtido,
        "erro_volume": abs(vol_obtido - v0),
    }


# ---------------------------------------------------------------------------
# Funções legadas preservadas para compatibilidade retroativa
# ---------------------------------------------------------------------------


def custo_total(x: float, y: float, z: float, custo_m2: float) -> float:
    """Custo total de uma caixa fechada com custo uniforme por m²."""
    return custo_caixa(x, y, z, ParametrosCusto.uniforme(custo_m2))


def resolver_analitico(v0: float, z_max: float, custo_m2: float) -> dict:
    """Solução analítica para o cubo irrestrito e para o caso restrito por z <= z_max."""
    custos = ParametrosCusto.uniforme(custo_m2)
    res = resolver_otimizacao_analitica(v0=v0, custos=custos, z_min=None, z_max=z_max, modo_altura="intervalo")
    regime_legado = (
        "Restrição de altura inativa (cubo viável)"
        if res["restricao_ativa"] == "nenhuma"
        else "Restrição de altura ativa (base quadrada)"
    )
    return {
        "regime": regime_legado,
        "lado_cubo": res["lado_cubo"],
        "area_cubo": res["area_cubo"],
        "custo_cubo": res["custo_cubo"],
        "x_opt": res["x_opt"],
        "y_opt": res["y_opt"],
        "z_opt": res["z_opt"],
        "area_opt": res["area_opt"],
        "custo_opt": res["custo_opt"],
        "lambda_opt": res["lambda_opt"],
        "segunda_ordem_3d": res["segunda_ordem_3d"],
        "segunda_ordem_ativa": res["segunda_ordem_ativa"],
    }


def hessiana_reduzida_xy(x: float, y: float, v0: float, custo_m2: float) -> np.ndarray:
    """
    Hessiana de F(x, y) = 2*c*(x*y + V0/y + V0/x) obtida substituindo z = V0/(x*y).
    Útil para verificar curvatura/mínimo na parametrização (x, y).
    """
    return hessiana_reduzida_geral_xy(x, y, v0, ParametrosCusto.uniforme(custo_m2))


def resolver_numerico(v0: float, z_max: float, custo_m2: float) -> dict:
    """Otimização numérica com SLSQP respeitando x*y*z = V0 e z <= z_max."""
    custos = ParametrosCusto.uniforme(custo_m2)
    return resolver_otimizacao_numerica(v0=v0, custos=custos, z_min=None, z_max=z_max, modo_altura="intervalo")


def gerar_graficos(v0: float, z_max: float, custo_m2: float, analitico: dict) -> None:
    """Gera gráficos de custo na fronteira ativa e de sensibilidade ao limite de altura."""
    x_vals = np.linspace(0.20, 1.20, 400)
    y_vals = v0 / (x_vals * z_max)
    c_fronteira = np.array([custo_total(x, y, z_max, custo_m2) for x, y in zip(x_vals, y_vals)])

    x_opt = analitico["x_opt"]
    c_opt = analitico["custo_opt"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x_vals * 100, c_fronteira, label=f"Custo na fronteira (z = {z_max * 100:.0f} cm)")
    ax.scatter([x_opt * 100], [c_opt], zorder=5, label=f"Ótimo: x = y = {x_opt * 100:.1f} cm (R$ {c_opt:.2f})")
    ax.set_title("Custo vs. Comprimento x na Fronteira Ativa (64 L, z_max = 25 cm)")
    ax.set_xlabel("Comprimento x (cm)  [com y = V0 / (x · z_max)]")
    ax.set_ylabel("Custo Total (R$)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig("custo_base_quadrada.png", dpi=150)
    plt.close(fig)

    z_max_grid = np.linspace(0.15, 0.50, 200)
    custos_grid = [resolver_analitico(v0, zm, custo_m2)["custo_opt"] for zm in z_max_grid]
    lado_cubo = analitico["lado_cubo"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(z_max_grid * 100, custos_grid, label="Custo ótimo com limite z_max")
    ax.axvline(lado_cubo * 100, linestyle=":", label=f"Altura do cubo irrestrito ({lado_cubo * 100:.1f} cm)")
    ax.scatter([z_max * 100], [analitico["custo_opt"]], zorder=5, label=f"Caso atual ({z_max * 100:.0f} cm)")
    ax.set_title("Sensibilidade do Custo Ótimo ao Limite de Altura z_max")
    ax.set_xlabel("Altura Máxima Permitida z_max (cm)")
    ax.set_ylabel("Custo Ótimo (R$)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig("sensibilidade_altura.png", dpi=150)
    plt.close(fig)


def main() -> None:
    # 1. Caso clássico (64 L, z_max = 25 cm, custo uniforme R$ 12/m²)
    volume_litros = 64.0
    v0 = volume_litros / 1000.0
    z_max = 0.25
    custo_m2 = 12.0

    x_base, y_base, z_base = 0.80, 0.40, 0.20
    custo_base = custo_total(x_base, y_base, z_base, custo_m2)

    ana = resolver_analitico(v0, z_max, custo_m2)
    num = resolver_numerico(v0, z_max, custo_m2)

    economia_abs = custo_base - ana["custo_opt"]
    economia_pct = (economia_abs / custo_base) * 100.0

    print("=== RESUMO DO MODELO CLÁSSICO (V0 = 64 L = 0.064 m³, z_max = 0.25 m) ===")
    print(f"Regime: {ana['regime']}")
    print(f"Cubo teórico (sem limite de altura): lado = {ana['lado_cubo'] * 100:.2f} cm | Custo = R$ {ana['custo_cubo']:.4f}\n")

    print("--- Comparação Analítico vs. Numérico (SLSQP) ---")
    print(
        f"Analítico -> x={ana['x_opt'] * 100:.4f} cm, y={ana['y_opt'] * 100:.4f} cm, "
        f"z={ana['z_opt'] * 100:.4f} cm | Custo = R$ {ana['custo_opt']:.4f}"
    )
    print(
        f"Numérico  -> x={num['x_num'] * 100:.4f} cm, y={num['y_num'] * 100:.4f} cm, "
        f"z={num['z_num'] * 100:.4f} cm | Custo = R$ {num['custo_num']:.4f}"
    )
    print(f"Volume numérico obtido: {num['volume_obtido'] * 1000:.4f} L (sucesso={num['sucesso']})\n")

    print("--- Comparação com Caso Base (80 cm x 40 cm x 20 cm) ---")
    print(f"Custo base: R$ {custo_base:.4f}")
    print(f"Custo ótimo: R$ {ana['custo_opt']:.4f}")
    print(f"Economia: R$ {economia_abs:.4f} ({economia_pct:.2f}%)\n")

    h3d = ana["segunda_ordem_3d"]
    print("Hessiana reduzida F(x, y) avaliada no cubo (x=y=40 cm):")
    print(h3d["hessiana_reduzida"])
    print(f"Determinante da Hessiana reduzida: {h3d['det_hessiana_reduzida']:.4f}")
    print(
        f"Hessiana orlada 3D -> |H̄₃| = {h3d['menor_orlada_3']:.6f}, "
        f"|H̄₄| = {h3d['menor_orlada_4']:.6f} (mínimo estrito = {h3d['eh_minimo_local_estrito']})"
    )

    # 2. Demonstração com catálogo de produtos + custo diferenciado por face
    from catalogo_produtos import SELECAO_INICIAL_PADRAO, calcular_restricoes_catalogo

    carga = calcular_restricoes_catalogo(SELECAO_INICIAL_PADRAO, fator_folga=1.2)
    custos_diff = ParametrosCusto.diferenciado(
        custo_base=18.0,
        custo_tampa=14.0,
        custo_lateral_x=11.0,
        custo_lateral_y=11.0,
        fator_aba_tampa=0.15,
    )
    ana_cat = resolver_otimizacao_analitica(
        v0=carga.volume_exigido_m3,
        custos=custos_diff,
        z_min=carga.altura_minima_m,
        z_max=None,
        modo_altura="intervalo",
    )
    num_cat = resolver_otimizacao_numerica(
        v0=carga.volume_exigido_m3,
        custos=custos_diff,
        z_min=carga.altura_minima_m,
        z_max=None,
        modo_altura="intervalo",
    )
    print("\n=== MODELO COM CATÁLOGO DE PRODUTOS E CUSTO DIFERENCIADO ===")
    print(
        f"Volume produtos = {carga.volume_produtos_litros:.2f} L | "
        f"Folga = {carga.fator_folga:.2f}x | V exigido = {carga.volume_exigido_litros:.2f} L | "
        f"z_min = {carga.altura_minima_cm:.1f} cm ({carga.item_mais_alto.nome if carga.item_mais_alto else '-'})"
    )
    print(f"Regime: {ana_cat['regime']}")
    print(
        f"Analítico -> {ana_cat['x_opt'] * 100:.2f} x {ana_cat['y_opt'] * 100:.2f} x "
        f"{ana_cat['z_opt'] * 100:.2f} cm | Custo = R$ {ana_cat['custo_opt']:.2f} | "
        f"λ = R$ {ana_cat['preco_sombra_por_litro']:.4f}/L"
    )
    print(
        f"SLSQP     -> {num_cat['x_num'] * 100:.2f} x {num_cat['y_num'] * 100:.2f} x "
        f"{num_cat['z_num'] * 100:.2f} cm | Custo = R$ {num_cat['custo_num']:.2f} "
        f"(sucesso={num_cat['sucesso']})"
    )

    gerar_graficos(v0, z_max, custo_m2, ana)
    print("\nGráficos salvos: 'custo_base_quadrada.png' e 'sensibilidade_altura.png'.")


if __name__ == "__main__":
    main()
