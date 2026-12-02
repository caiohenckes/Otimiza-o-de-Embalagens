"""Testes unitários para o catálogo de 250 produtos, reforço estrutural e otimização de Cálculo II."""

from __future__ import annotations

import unittest

import numpy as np

from catalogo_produtos import (
    CATALOGO_PADRAO,
    CATALOGO_POR_ID,
    CATEGORIAS_CATALOGO,
    LIMITE_CARACTERES_NOME,
    PERFIS_CUSTO_MERCADO,
    PRESETS_PEDIDOS,
    calcular_restricoes_catalogo,
)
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
    def test_integridade_catalogo_250_itens(self) -> None:
        self.assertEqual(len(CATALOGO_PADRAO), 250)
        self.assertEqual(len(CATALOGO_POR_ID), 250)

        ids_esperados = {f"SKU-{i:03d}" for i in range(1, 251)}
        self.assertEqual(set(CATALOGO_POR_ID.keys()), ids_esperados)

        nomes = {p.nome for p in CATALOGO_PADRAO}
        self.assertEqual(len(nomes), 250)

        categorias_presentes = {p.categoria for p in CATALOGO_PADRAO}
        self.assertEqual(categorias_presentes, set(CATEGORIAS_CATALOGO))

        for cat in CATEGORIAS_CATALOGO:
            qtd_cat = sum(1 for p in CATALOGO_PADRAO if p.categoria == cat)
            self.assertGreaterEqual(qtd_cat, 80, f"Categoria '{cat}' sub-representada: {qtd_cat}")

        for prod in CATALOGO_PADRAO:
            self.assertLessEqual(
                len(prod.nome),
                LIMITE_CARACTERES_NOME,
                f"Nome muito longo ({len(prod.nome)} chars): {prod.nome}",
            )
            self.assertNotIn("SKU-", prod.nome)
            self.assertGreater(prod.comprimento_cm, 0.0)
            self.assertGreater(prod.largura_cm, 0.0)
            self.assertGreater(prod.altura_cm, 0.0)
            vol_esperado = (prod.comprimento_cm * prod.largura_cm * prod.altura_cm) / 1_000_000.0
            self.assertAlmostEqual(prod.volume_m3, vol_esperado, places=12)
            self.assertAlmostEqual(prod.volume_litros, vol_esperado * 1000.0, places=9)
            self.assertIsInstance(prod.fragil_ou_pesado, bool)
            self.assertIsInstance(prod.exige_em_pe, bool)

        self.assertTrue(any(p.fragil_ou_pesado for p in CATALOGO_PADRAO))
        self.assertTrue(any(not p.fragil_ou_pesado for p in CATALOGO_PADRAO))
        self.assertTrue(any(p.exige_em_pe for p in CATALOGO_PADRAO))

    def test_presets_e_perfis_custo_mercado(self) -> None:
        self.assertGreaterEqual(len(PRESETS_PEDIDOS), 3)
        for nome_preset, selecao in PRESETS_PEDIDOS.items():
            self.assertGreater(len(selecao), 0, f"Preset vazio: {nome_preset}")
            res = calcular_restricoes_catalogo(selecao, fator_folga=1.2)
            self.assertGreater(res.volume_exigido_m3, 0.0)
            self.assertGreater(res.altura_minima_m, 0.0)
            self.assertIsNotNone(res.item_mais_alto)

        self.assertAlmostEqual(PERFIS_CUSTO_MERCADO["onda_simples"].custo_referencia_m2, 6.50, places=2)
        self.assertAlmostEqual(PERFIS_CUSTO_MERCADO["onda_dupla"].custo_referencia_m2, 11.80, places=2)
        self.assertAlmostEqual(PERFIS_CUSTO_MERCADO["tripla_onda"].custo_referencia_m2, 18.50, places=2)
        self.assertAlmostEqual(PERFIS_CUSTO_MERCADO["onda_dupla"].parametros.fator_aba_tampa, 0.15, places=6)

    def test_calculo_volume_com_folga_multiplas_quantidades_e_altura_minima(self) -> None:
        # SKU-168: Garrafa Térmica Inox 1 L (h = 31.0 cm, fragil_ou_pesado=True, exige_em_pe=True)
        # SKU-072: Livro Técnico Cálculo II (h = 4.2 cm, fragil_ou_pesado=False, exige_em_pe=False)
        selecao = {"SKU-168": 5, "SKU-072": 12}
        res = calcular_restricoes_catalogo(selecao, fator_folga=1.25)

        v_esperado_bruto = (
            5 * CATALOGO_POR_ID["SKU-168"].volume_m3
            + 12 * CATALOGO_POR_ID["SKU-072"].volume_m3
        )
        self.assertAlmostEqual(res.volume_produtos_m3, v_esperado_bruto, places=10)
        self.assertAlmostEqual(res.volume_exigido_m3, v_esperado_bruto * 1.25, places=10)
        self.assertAlmostEqual(res.altura_minima_cm, 31.0, places=6)
        self.assertEqual(res.item_mais_alto.id, "SKU-168")
        self.assertEqual(res.total_unidades, 17)
        self.assertTrue(res.contem_fragil_ou_pesado)
        self.assertTrue(res.exige_reforco_estrutural)
        self.assertEqual(res.perfil_custo_recomendado, "onda_dupla")
        self.assertAlmostEqual(res.altura_minima_em_pe_cm, 31.0, places=6)

    def test_acionamento_reforco_estrutural_leve_vs_construcao(self) -> None:
        res_leve = calcular_restricoes_catalogo(
            PRESETS_PEDIDOS["Pedido Leve Papelaria"],
            fator_folga=1.15,
        )
        self.assertFalse(res_leve.contem_fragil_ou_pesado)
        self.assertFalse(res_leve.contem_construcao)
        self.assertFalse(res_leve.exige_reforco_estrutural)
        self.assertEqual(res_leve.perfil_custo_recomendado, "onda_simples")

        res_obra = calcular_restricoes_catalogo(
            PRESETS_PEDIDOS["Carga Pesada Construção"],
            fator_folga=1.20,
        )
        self.assertTrue(res_obra.contem_construcao)
        self.assertTrue(res_obra.exige_reforco_estrutural)
        self.assertEqual(res_obra.perfil_custo_recomendado, "onda_dupla")

    def test_inviabilidade_z_min_maior_que_z_max(self) -> None:
        res = calcular_restricoes_catalogo({"SKU-168": 1}, fator_folga=1.2, z_max_m=0.25)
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
        carga = calcular_restricoes_catalogo({"SKU-168": 2}, fator_folga=1.2)
        custos = PERFIS_CUSTO_MERCADO[carga.perfil_custo_recomendado].parametros

        ana = resolver_otimizacao_analitica(
            v0=carga.volume_exigido_m3,
            custos=custos,
            z_min=carga.altura_minima_m,
            z_max=0.45,
            modo_altura="intervalo",
        )
        num = resolver_otimizacao_numerica(
            v0=carga.volume_exigido_m3,
            custos=custos,
            z_min=carga.altura_minima_m,
            z_max=0.45,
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
                custos=ParametrosCusto.uniforme(6.50),
                z_min=0.31,
                z_max=0.25,
                modo_altura="intervalo",
            )


if __name__ == "__main__":
    unittest.main()
