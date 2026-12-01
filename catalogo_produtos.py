"""Catálogo de produtos e geração de restrições geométricas para a embalagem."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class Produto:
    """Representa um item selecionável do catálogo com dimensões em centímetros."""

    id: str
    nome: str
    categoria: str
    comprimento_cm: float
    largura_cm: float
    altura_cm: float
    descricao: str = ""

    @property
    def comprimento_m(self) -> float:
        return self.comprimento_cm / 100.0

    @property
    def largura_m(self) -> float:
        return self.largura_cm / 100.0

    @property
    def altura_m(self) -> float:
        return self.altura_cm / 100.0

    @property
    def volume_m3(self) -> float:
        return self.comprimento_m * self.largura_m * self.altura_m

    @property
    def volume_litros(self) -> float:
        return self.volume_m3 * 1000.0


@dataclass(frozen=True)
class ItemSelecionado:
    """Item selecionado pelo usuário com sua quantidade e volume subtotal."""

    produto: Produto
    quantidade: int

    @property
    def volume_total_m3(self) -> float:
        return self.produto.volume_m3 * self.quantidade

    @property
    def volume_total_litros(self) -> float:
        return self.volume_total_m3 * 1000.0


@dataclass(frozen=True)
class RestricoesCatalogo:
    """Restrições agregadas geradas pela seleção de itens do catálogo."""

    itens: tuple[ItemSelecionado, ...]
    fator_folga: float
    volume_produtos_m3: float
    volume_exigido_m3: float
    altura_minima_m: float
    item_mais_alto: Produto | None
    maior_dimensao_horizontal_m: float
    z_max_m: float | None = None

    @property
    def volume_produtos_litros(self) -> float:
        return self.volume_produtos_m3 * 1000.0

    @property
    def volume_exigido_litros(self) -> float:
        return self.volume_exigido_m3 * 1000.0

    @property
    def altura_minima_cm(self) -> float:
        return self.altura_minima_m * 100.0

    @property
    def total_unidades(self) -> int:
        return sum(item.quantidade for item in self.itens)

    @property
    def viavel_com_z_max(self) -> bool:
        if self.z_max_m is None:
            return True
        return self.altura_minima_m <= self.z_max_m + 1e-9


CATALOGO_PADRAO: tuple[Produto, ...] = (
    Produto(
        id="garrafa_azeite",
        nome="Garrafa de Azeite 500 mL",
        categoria="Alimentos",
        comprimento_cm=7.0,
        largura_cm=7.0,
        altura_cm=28.0,
        descricao="Item alto que frequentemente ativa a restrição de altura mínima.",
    ),
    Produto(
        id="caixa_leite",
        nome="Caixa de Leite 1 L",
        categoria="Bebidas",
        comprimento_cm=7.5,
        largura_cm=7.5,
        altura_cm=19.5,
        descricao="Embalagem retangular padrão de 1 litro.",
    ),
    Produto(
        id="pote_cafe",
        nome="Pote de Café Solúvel 200 g",
        categoria="Alimentos",
        comprimento_cm=9.5,
        largura_cm=9.5,
        altura_cm=16.5,
        descricao="Pote rígido de médio porte.",
    ),
    Produto(
        id="livro_tecnico",
        nome="Livro Técnico (Cálculo II)",
        categoria="Livraria",
        comprimento_cm=24.0,
        largura_cm=17.0,
        altura_cm=4.0,
        descricao="Item plano e largo com baixa altura.",
    ),
    Produto(
        id="caixa_tenis",
        nome="Caixa de Tênis",
        categoria="Vestuário",
        comprimento_cm=32.0,
        largura_cm=20.0,
        altura_cm=12.0,
        descricao="Volume alto e formato alongado.",
    ),
    Produto(
        id="frasco_xampu",
        nome="Frasco de Xampu 400 mL",
        categoria="Higiene",
        comprimento_cm=8.0,
        largura_cm=5.0,
        altura_cm=22.0,
        descricao="Frasco vertical estreito e alto.",
    ),
    Produto(
        id="pacote_arroz",
        nome="Pacote de Arroz 5 kg",
        categoria="Alimentos",
        comprimento_cm=30.0,
        largura_cm=20.0,
        altura_cm=10.0,
        descricao="Volume considerável com altura moderada.",
    ),
    Produto(
        id="kit_canecas",
        nome="Caixa com 4 Canecas",
        categoria="Utilidades",
        comprimento_cm=22.0,
        largura_cm=22.0,
        altura_cm=11.0,
        descricao="Base quadrada compacta.",
    ),
    Produto(
        id="garrafa_termica",
        nome="Garrafa Térmica 1 L",
        categoria="Utilidades",
        comprimento_cm=10.5,
        largura_cm=10.5,
        altura_cm=31.0,
        descricao="Item bem alto, útil para testar conflito entre z_min e z_max.",
    ),
)

CATALOGO_POR_ID: dict[str, Produto] = {p.id: p for p in CATALOGO_PADRAO}

SELECAO_INICIAL_PADRAO: dict[str, int] = {
    "caixa_leite": 4,
    "pote_cafe": 2,
    "caixa_tenis": 2,
    "kit_canecas": 2,
}


def calcular_restricoes_catalogo(
    quantidades_por_id: Mapping[str, int],
    fator_folga: float = 1.2,
    z_max_m: float | None = None,
    catalogo: Mapping[str, Produto] | None = None,
) -> RestricoesCatalogo:
    """
    Calcula o volume exigido V = (sum q_i * v_i) * f_folga e a altura mínima z_min = max(h_i)
    a partir dos itens selecionados do catálogo.
    """
    if fator_folga < 1.0:
        raise ValueError("O fator de folga deve ser maior ou igual a 1.0.")

    mapa_catalogo = catalogo if catalogo is not None else CATALOGO_POR_ID
    itens_selecionados: list[ItemSelecionado] = []

    for prod_id, qtd in quantidades_por_id.items():
        if qtd < 0:
            raise ValueError(f"Quantidade negativa para o produto '{prod_id}'.")
        if qtd == 0:
            continue
        if prod_id not in mapa_catalogo:
            raise KeyError(f"Produto '{prod_id}' não encontrado no catálogo.")
        itens_selecionados.append(ItemSelecionado(produto=mapa_catalogo[prod_id], quantidade=int(qtd)))

    if not itens_selecionados:
        return RestricoesCatalogo(
            itens=(),
            fator_folga=fator_folga,
            volume_produtos_m3=0.0,
            volume_exigido_m3=0.0,
            altura_minima_m=0.0,
            item_mais_alto=None,
            maior_dimensao_horizontal_m=0.0,
            z_max_m=z_max_m,
        )

    volume_produtos = sum(item.volume_total_m3 for item in itens_selecionados)
    volume_exigido = volume_produtos * fator_folga
    item_mais_alto = max(itens_selecionados, key=lambda it: it.produto.altura_m).produto
    maior_horizontal = max(
        max(item.produto.comprimento_m, item.produto.largura_m)
        for item in itens_selecionados
    )

    return RestricoesCatalogo(
        itens=tuple(itens_selecionados),
        fator_folga=fator_folga,
        volume_produtos_m3=volume_produtos,
        volume_exigido_m3=volume_exigido,
        altura_minima_m=item_mais_alto.altura_m,
        item_mais_alto=item_mais_alto,
        maior_dimensao_horizontal_m=maior_horizontal,
        z_max_m=z_max_m,
    )
