"""Testes unitários para o catálogo de produtos e o modelo de otimização."""

from __future__ import annotations

import unittest

import numpy as np

from catalogo_produtos import CATALOGO_POR_ID, calcular_restricoes_catalogo
from otimizacao_embalagem import (
    ParametrosCusto,
    custo_total,
    hessiana_reduzida_xy,
    resolver_analitico,
    resolver_numerico,
    resolver_otimizacao_analitica,
    resolver_otimizacao_numerica,
)


class TestCatalogoProdutos(unittest.TestCase):
    def test_calculo_volume_com_folga_e_altura_minima(self) -> None:
        selecao = {"garrafa_azeite": 2, "livro_tecnico": 3}
        res = calcular_restricoes_catalogo(selecao, fator_folga=1.2)

        v_esperado_bruto = (
            2 * CATALOGO_POR_ID["garrafa_azeite"].volume_m3
            + 3 * CATALOGO_POR_ID["livro_tecnico"].volume_m3
        )
        self.assertAlmostEqual(res.volume_produtos_m3, v_esperado_bruto, places=10)
        self.assertAlmostEqual(res.volume_exigido_m3, v_esperado_bruto * 1.2, places=10)
        self.assertAlmostEqual(res.altura_minima_cm, 28.0, places=6)
        self.assertEqual(res.item_mais_alto.id, "garrafa_azeite")
        self.assertEqual(res.total_unidades, 5)

    def test_inviabilidade_z_min_maior_que_z_max(self) -> None:
        res = calcular_restricoes_catalogo({"garrafa_termica": 1}, fator_folga=1.2, z_max_m=0.25)
        self.assertFalse(res.viavel_com_z_max)


class TestOtimizacaoEmbalagem(unittest.TestCase):
    def test_retrocompatibilidade_funcoes_legadas(self) -> None:
        v0 = 0.064
        z_max = 0.25
        c = 12.0

        ana = resolver_analitico(v0, z_max, c)
        num = resolver_numerico(v0, z_max, c)
        self.assertTrue(num["sucesso"])
        self.assertAlmostEqual(ana["lado_cubo"], 0.40, places=8)
        self.assertAlmostEqual(ana["z_opt"], 0.25, places=8)
        self.assertAlmostEqual(ana["x_opt"], np.sqrt(v0 / z_max), places=8)
        self.assertAlmostEqual(ana["custo_opt"], num["custo_num"], places=5)
        self.assertAlmostEqual(custo_total(0.4, 0.4, 0.4, c), ana["custo_cubo"], places=8)

        hess = hessiana_reduzida_xy(0.4, 0.4, v0, c)
        self.assertGreater(hess[0, 0], 0.0)
        self.assertGreater(np.linalg.det(hess), 0.0)

    def test_custo_diferenciado_assimetrico_lagrange_vs_slsqp(self) -> None:
        v0 = 0.045
        custos = ParametrosCusto.diferenciado(
            custo_base=18.0,
            custo_tampa=14.0,
            custo_lateral_x=10.0,
            custo_lateral_y=15.0,
            fator_aba_tampa=0.15,
        )
        ana = resolver_otimizacao_analitica(v0=v0, custos=custos, modo_altura="irrestrito")
        num = resolver_otimizacao_numerica(v0=v0, custos=custos, modo_altura="irrestrito")

        self.assertTrue(num["sucesso"])
        # Solução estritamente não-cúbica (x != y != z)
        self.assertNotAlmostEqual(ana["x_opt"], ana["y_opt"], places=3)
        self.assertNotAlmostEqual(ana["y_opt"], ana["z_opt"], places=3)

        self.assertAlmostEqual(ana["x_opt"], num["x_num"], places=4)
        self.assertAlmostEqual(ana["y_opt"], num["y_num"], places=4)
        self.assertAlmostEqual(ana["z_opt"], num["z_num"], places=4)
        self.assertAlmostEqual(ana["custo_opt"], num["custo_num"], places=5)
        self.assertLess(ana["norma_residuo_kkt"], 1e-10)

        h3d = ana["segunda_ordem_3d"]
        self.assertTrue(h3d["eh_minimo_local_estrito"])
        self.assertLess(h3d["menor_orlada_3"], 0.0)
        self.assertLess(h3d["menor_orlada_4"], 0.0)
        self.assertGreater(h3d["det_hessiana_reduzida"], 0.0)

    def test_restricao_z_min_ativa_pelo_catalogo(self) -> None:
        # Poucos itens altos -> cubo teórico menor que z_min -> z_min fica ativo
        carga = calcular_restricoes_catalogo({"garrafa_azeite": 2}, fator_folga=1.2)
        custos = ParametrosCusto.uniforme(12.0)

        ana = resolver_otimizacao_analitica(
            v0=carga.volume_exigido_m3,
            custos=custos,
            z_min=carga.altura_minima_m,
            z_max=0.40,
            modo_altura="intervalo",
        )
        num = resolver_otimizacao_numerica(
            v0=carga.volume_exigido_m3,
            custos=custos,
            z_min=carga.altura_minima_m,
            z_max=0.40,
            modo_altura="intervalo",
        )

        self.assertEqual(ana["restricao_ativa"], "z_min")
        self.assertAlmostEqual(ana["z_opt"], carga.altura_minima_m, places=8)
        self.assertGreater(ana["mu_min"], 0.0)
        self.assertLess(ana["norma_residuo_kkt"], 1e-10)
        self.assertTrue(num["sucesso"])
        self.assertAlmostEqual(ana["custo_opt"], num["custo_num"], places=5)
        self.assertTrue(ana["segunda_ordem_ativa"]["eh_minimo_local_estrito"])
        self.assertLess(ana["segunda_ordem_ativa"]["det_orlada_2d"], 0.0)

    def test_modo_altura_fixa_2d(self) -> None:
        v0 = 0.030
        h = 0.28
        custos = ParametrosCusto.diferenciado(16.0, 14.0, 10.0, 14.0, fator_aba_tampa=0.10)

        ana = resolver_otimizacao_analitica(v0=v0, custos=custos, modo_altura="altura_fixa", z_fixo=h)
        num = resolver_otimizacao_numerica(v0=v0, custos=custos, modo_altura="altura_fixa", z_fixo=h)

        self.assertEqual(ana["restricao_ativa"], "altura_fixa")
        self.assertTrue(num["sucesso"])
        self.assertAlmostEqual(ana["x_opt"] * ana["y_opt"] * ana["z_opt"], v0, places=9)
        self.assertAlmostEqual(ana["x_opt"], num["x_num"], places=4)
        self.assertAlmostEqual(ana["y_opt"], num["y_num"], places=4)
        self.assertAlmostEqual(ana["custo_opt"], num["custo_num"], places=5)
        self.assertTrue(ana["segunda_ordem_ativa"]["eh_minimo_local_estrito"])

    def test_erro_quando_inviavel(self) -> None:
        with self.assertRaises(ValueError):
            resolver_otimizacao_analitica(
                v0=0.050,
                custos=ParametrosCusto.uniforme(12.0),
                z_min=0.31,
                z_max=0.25,
                modo_altura="intervalo",
            )


if __name__ == "__main__":
    unittest.main()
