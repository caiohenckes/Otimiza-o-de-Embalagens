"""Catálogo diverso de 250 produtos de multiutilidades, presets e custos de mercado.

Separação de responsabilidades:
- Este módulo modela o domínio físico do pedido (250 SKUs com nomes curtos de até 32
  caracteres, quantidades, folga, altura mínima z_min e indicação de reforço estrutural).
- A otimização geométrica contínua via Multiplicadores de Lagrange, KKT, Hessianas e SLSQP
  permanece 100% isolada em ``otimizacao_embalagem.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping

from otimizacao_embalagem import ParametrosCusto

CategoriaProduto = Literal[
    "Escritório e Papelaria",
    "Material de Construção e Ferramentas",
    "Utilidades Domésticas e Casa",
]

CATEGORIAS_CATALOGO: tuple[CategoriaProduto, ...] = (
    "Escritório e Papelaria",
    "Material de Construção e Ferramentas",
    "Utilidades Domésticas e Casa",
)

PerfilCustoId = Literal["onda_simples", "onda_dupla", "tripla_onda"]
LIMITE_CARACTERES_NOME = 32


@dataclass(frozen=True)
class Produto:
    """Representa um SKU do catálogo de multiutilidades com dimensões em centímetros."""

    id: str
    nome: str
    categoria: CategoriaProduto
    comprimento_cm: float
    largura_cm: float
    altura_cm: float
    fragil_ou_pesado: bool = False
    exige_em_pe: bool = False
    descricao: str = ""

    def __post_init__(self) -> None:
        if len(self.nome) > LIMITE_CARACTERES_NOME:
            raise ValueError(
                f"Nome do produto '{self.id}' excede {LIMITE_CARACTERES_NOME} caracteres: "
                f"'{self.nome}' ({len(self.nome)})."
            )
        if self.comprimento_cm <= 0 or self.largura_cm <= 0 or self.altura_cm <= 0:
            raise ValueError(f"Dimensões inválidas para o produto '{self.id}'.")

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
    """Item selecionado pelo usuário com sua quantidade inteira e volume subtotal."""

    produto: Produto
    quantidade: int

    @property
    def volume_total_m3(self) -> float:
        return self.produto.volume_m3 * self.quantidade

    @property
    def volume_total_litros(self) -> float:
        return self.volume_total_m3 * 1000.0


@dataclass(frozen=True)
class PerfilCustoMercado:
    """Especificação de papelão ondulado baseada em preços médios do mercado brasileiro."""

    id: PerfilCustoId
    nome: str
    rotulo_curto: str
    custo_referencia_m2: float
    descricao_tecnica: str
    parametros: ParametrosCusto


PERFIS_CUSTO_MERCADO: dict[PerfilCustoId, PerfilCustoMercado] = {
    "onda_simples": PerfilCustoMercado(
        id="onda_simples",
        nome="Papelão Onda Simples (Padrão)",
        rotulo_curto="Onda Simples (Padrão - R$ 6,50/m²)",
        custo_referencia_m2=6.50,
        descricao_tecnica=(
            "Chapa simples (onda B/C) a R$ 6,50/m² em todas as faces. "
            "Indicada para pedidos leves sem itens frágeis ou de construção."
        ),
        parametros=ParametrosCusto.uniforme(6.50),
    ),
    "onda_dupla": PerfilCustoMercado(
        id="onda_dupla",
        nome="Papelão Onda Dupla (Reforçado)",
        rotulo_curto="Onda Dupla (Reforçado - R$ 11,80/m²)",
        custo_referencia_m2=11.80,
        descricao_tecnica=(
            "Chapa dupla (onda BC) com base reforçada (R$ 13,20/m²), tampa (R$ 11,80/m²) "
            "com aba extra de fechamento (+15%) e laterais a R$ 11,80/m²."
        ),
        parametros=ParametrosCusto.diferenciado(
            custo_base=13.20,
            custo_tampa=11.80,
            custo_lateral_x=11.80,
            custo_lateral_y=11.80,
            fator_aba_tampa=0.15,
        ),
    ),
    "tripla_onda": PerfilCustoMercado(
        id="tripla_onda",
        nome="Papelão Tripla Onda (Pesado)",
        rotulo_curto="Tripla Onda (Pesado - R$ 18,50/m²)",
        custo_referencia_m2=18.50,
        descricao_tecnica=(
            "Chapa tripla industrial de alta compressão com base extra-reforçada (R$ 20,50/m²), "
            "tampa (R$ 18,50/m²) com aba (+15%) e laterais a R$ 18,50/m²."
        ),
        parametros=ParametrosCusto.diferenciado(
            custo_base=20.50,
            custo_tampa=18.50,
            custo_lateral_x=18.50,
            custo_lateral_y=18.50,
            fator_aba_tampa=0.15,
        ),
    ),
}


@dataclass(frozen=True)
class RestricoesCatalogo:
    """Restrições físicas consolidadas geradas pela seleção de SKUs do pedido."""

    itens: tuple[ItemSelecionado, ...]
    fator_folga: float
    volume_produtos_m3: float
    volume_exigido_m3: float
    altura_minima_m: float
    item_mais_alto: Produto | None
    maior_dimensao_horizontal_m: float
    contem_fragil_ou_pesado: bool = False
    contem_construcao: bool = False
    itens_frageis_ou_pesados: tuple[Produto, ...] = ()
    itens_exigem_em_pe: tuple[Produto, ...] = ()
    altura_minima_em_pe_m: float = 0.0
    item_mais_alto_em_pe: Produto | None = None
    perfil_custo_recomendado: PerfilCustoId = "onda_simples"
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
    def altura_minima_em_pe_cm(self) -> float:
        return self.altura_minima_em_pe_m * 100.0

    @property
    def total_unidades(self) -> int:
        return sum(item.quantidade for item in self.itens)

    @property
    def exige_reforco_estrutural(self) -> bool:
        return self.contem_fragil_ou_pesado or self.contem_construcao

    @property
    def viavel_com_z_max(self) -> bool:
        if self.z_max_m is None:
            return True
        return self.altura_minima_m <= self.z_max_m + 1e-9


# ---------------------------------------------------------------------------
# Catálogo diverso: exatamente 250 SKUs (84 Escritório + 83 Construção + 83 Casa)
# Todos os nomes têm no máximo 32 caracteres e no máximo 2–3 variações por tipo.
# Formato: (nome, comprimento_cm, largura_cm, altura_cm, fragil_ou_pesado, exige_em_pe)
# ---------------------------------------------------------------------------

_ITENS_ESCRITORIO: tuple[tuple[str, float, float, float, bool, bool], ...] = (
    ("Resma Papel A4 75g (500 fls)", 29.7, 21.0, 5.2, True, False),
    ("Resma Papel A4 90g (500 fls)", 29.7, 21.0, 6.0, True, False),
    ("Papel Fotográfico A4 (50 fls)", 30.2, 21.5, 1.8, False, False),
    ("Papel Cartão A4 (50 fls)", 30.0, 21.2, 2.5, False, False),
    ("Papel Sulfite A3 (250 fls)", 42.0, 29.7, 3.0, True, False),
    ("Fichário 4 Argolas Capa Dura", 31.5, 26.0, 4.5, False, False),
    ("Fichário Executivo com Zíper", 34.0, 27.5, 5.5, False, False),
    ("Pasta AZ Ofício Lombada Larga", 34.5, 28.5, 7.8, False, False),
    ("Pasta Sanfonada A4 12 Div.", 33.0, 24.0, 4.0, False, False),
    ("Pasta Catálogo 100 Envelopes", 33.5, 24.5, 3.8, False, False),
    ("Pastas Suspensas Kraft (25 un)", 39.0, 25.0, 9.0, False, False),
    ("Caixa Arquivo Polionda Ofício", 36.0, 13.5, 25.0, False, False),
    ("Caixa Arquivo Kraft (5 un)", 38.0, 26.0, 4.5, False, False),
    ("Organizador Mesa 3 Gavetas", 25.0, 18.0, 16.5, False, False),
    ("Organizador Aramado 6 Div.", 22.0, 14.5, 13.0, False, False),
    ("Organizador Acrílico Cristal", 24.0, 15.0, 11.5, True, False),
    ("Porta-Canetas Aramado", 9.5, 9.5, 11.0, False, True),
    ("Porta-Revistas Vertical", 25.5, 9.0, 31.0, False, True),
    ("Bandeja Tripla Documentos A4", 35.0, 25.5, 24.0, False, False),
    ("Suporte Monitor em Aço", 37.0, 23.5, 12.0, True, False),
    ("Suporte Notebook Alumínio", 26.0, 22.5, 5.0, False, False),
    ("Apoio Ergonômico para Pés", 42.0, 30.0, 11.0, True, False),
    ("Grampeador Mesa 25 Folhas", 16.5, 4.5, 6.2, False, False),
    ("Grampeador Pesado 100 Folhas", 28.0, 7.5, 19.5, True, False),
    ("Grampos 26/6 (caixa 5.000 un)", 11.5, 7.0, 5.2, False, False),
    ("Perfurador 2 Furos (40 fls)", 14.0, 11.5, 10.5, True, False),
    ("Perfurador Pesado 100 Folhas", 26.0, 14.0, 17.0, True, False),
    ("Guilhotina Papel A4 Metálica", 38.0, 27.0, 7.0, True, False),
    ("Refiladora Papel A4 c/ Régua", 36.5, 12.0, 3.5, False, False),
    ("Calculadora Mesa 12 Dígitos", 19.5, 14.5, 4.0, False, False),
    ("Calculadora Científica 240 F.", 17.5, 9.5, 2.8, False, False),
    ("Caneta Azul 1.0 mm (50 un)", 15.5, 11.0, 6.5, False, False),
    ("Caneta Preta 0.7 mm (50 un)", 15.5, 11.0, 6.5, False, False),
    ("Marcador Texto Pastel (12 un)", 16.0, 13.0, 2.5, False, False),
    ("Marcador Quadro Branco (12 un)", 15.0, 11.5, 4.0, False, False),
    ("Marcador Permanente (12 un)", 15.0, 11.5, 4.0, False, False),
    ("Lápis Grafite HB (72 un)", 19.5, 9.5, 5.5, False, False),
    ("Lápis de Cor 48 Cores", 34.0, 19.5, 2.5, False, False),
    ("Bloco Adesivo 76x76 (12 un)", 16.0, 16.0, 6.5, False, False),
    ("Caderno 10 Matérias 200 fls", 27.5, 20.0, 2.4, False, False),
    ("Caderno 20 Matérias 400 fls", 27.5, 20.0, 4.2, False, False),
    ("Kit Caderno Brochura (5 un)", 28.0, 20.5, 4.5, False, False),
    ("Agenda Diária Executiva", 21.5, 15.0, 2.8, False, False),
    ("Planner Semanal de Mesa", 30.0, 21.5, 1.5, False, False),
    ("Envelope Kraft A4 (100 un)", 34.5, 25.0, 6.5, False, False),
    ("Envelope Carta Branco (250 un)", 24.0, 12.5, 8.5, False, False),
    ("Prancheta Acrílica A4", 33.0, 23.0, 2.2, True, False),
    ("Quadro Branco 40x30 cm", 40.5, 30.5, 2.5, True, False),
    ("Quadro de Cortiça 40x30 cm", 40.5, 30.5, 2.5, False, False),
    ("Apagador Magnético (6 un)", 18.0, 15.0, 9.0, False, False),
    ("Limpador Quadro Branco 500 mL", 7.5, 7.5, 22.5, False, True),
    ("Refil Tinta Preto 120 mL", 6.5, 6.5, 15.5, False, True),
    ("Kit Tinta Impressora CMYK", 14.5, 14.5, 15.5, True, True),
    ("Toner Laser Monocromático", 34.0, 12.5, 14.0, True, False),
    ("Cola Branca Escolar 1 kg", 9.0, 9.0, 23.5, False, True),
    ("Cola Bastão 40 g (12 un)", 16.0, 12.0, 12.5, False, True),
    ("Fita Corretiva (caixa 12 un)", 18.0, 14.0, 5.5, False, False),
    ("Carimbo Datador Automático", 9.0, 6.5, 10.5, False, True),
    ("Almofada Carimbo nº 3 (6 un)", 16.0, 12.5, 9.0, False, False),
    ("Tesoura Inox 21 cm (3 un)", 23.0, 10.0, 3.0, False, False),
    ("Estilete Largo 18 mm (12 un)", 18.5, 12.5, 5.5, False, False),
    ("Suporte Fita Adesiva Pesado", 21.0, 9.5, 11.0, True, False),
    ("Fita Transparente 48mm (6 un)", 20.5, 10.5, 15.0, False, False),
    ("Clipes nº 2/0 (10 caixas)", 16.0, 11.0, 6.0, False, False),
    ("Prendedor Binder 32 mm (48)", 15.0, 11.0, 7.5, False, False),
    ("Etiqueta Térmica 100x150 mm", 12.0, 12.0, 11.0, False, True),
    ("Bobina Térmica 80 mm (15 un)", 28.0, 17.0, 16.5, True, False),
    ("Plastificadora Térmica A4", 36.0, 15.0, 9.5, True, False),
    ("Polaseal A4 (100 un)", 31.0, 22.5, 3.0, False, False),
    ("Fragmentadora de Papel 10 L", 32.0, 19.0, 31.5, True, True),
    ("Mousepad Ergonômico em Gel", 25.0, 21.5, 2.6, False, False),
    ("Livro Técnico Cálculo II", 24.5, 17.5, 4.2, False, False),
    ("Dicionário de Mesa Capa Dura", 23.5, 16.5, 6.5, True, False),
    ("Teclado USB Slim ABNT2", 44.0, 14.5, 3.0, False, False),
    ("Mouse Sem Fio Óptico", 13.0, 8.5, 5.0, False, False),
    ("Hub USB 4 Portas 3.0", 14.0, 8.0, 3.0, False, False),
    ("Webcam Full HD 1080p", 12.0, 9.5, 6.5, True, False),
    ("Headset Escritório USB", 21.0, 18.0, 8.5, False, False),
    ("Luminária Barra Monitor LED", 45.0, 9.0, 5.5, True, False),
    ("Caixa Giz Branco (64 un)", 15.0, 9.5, 8.5, True, False),
    ("Régua Aço Inox 30 cm (6 un)", 32.0, 4.5, 2.0, False, False),
    ("Compasso Técnico Metálico", 18.0, 6.5, 2.5, False, False),
    ("Espiral Encadernação (50 un)", 31.0, 14.0, 12.0, False, False),
    ("Cofre Portátil com Chaves", 25.0, 18.5, 9.5, True, False),
)

_ITENS_CONSTRUCAO: tuple[tuple[str, float, float, float, bool, bool], ...] = (
    ("Caixa Parafuso Drywall (1000)", 13.0, 9.5, 8.5, True, False),
    ("Caixa Parafuso Madeira (500)", 14.0, 10.0, 9.0, True, False),
    ("Prego 17x27 (pacote 1 kg)", 13.5, 8.5, 5.5, True, False),
    ("Buchas Nylon S8 (250 un)", 16.5, 11.5, 8.0, False, False),
    ("Kit Buchas em Maleta", 24.0, 17.0, 4.8, False, False),
    ("Rebite Alumínio (500 un)", 12.5, 9.0, 7.5, True, False),
    ("Arruelas e Porcas M8 (300)", 13.5, 9.5, 7.0, True, False),
    ("Lata Tinta Acrílica 3,6 L", 17.2, 17.2, 19.5, True, True),
    ("Lata Tinta Esmalte 900 mL", 11.0, 11.0, 12.5, True, True),
    ("Verniz Marítimo 900 mL", 11.0, 11.0, 12.5, True, True),
    ("Selador Acrílico 3,6 L", 17.5, 17.5, 20.0, True, True),
    ("Massa Corrida PVA 3,6 L", 19.0, 19.0, 18.5, True, True),
    ("Impermeabilizante 3,6 kg", 18.5, 18.5, 19.5, True, True),
    ("Aguarrás Mineral 900 mL", 9.0, 9.0, 23.0, True, True),
    ("Thinner Diluente 900 mL", 9.0, 9.0, 23.0, True, True),
    ("Tinta Spray Preto 400 mL", 6.8, 6.8, 20.5, True, True),
    ("Spray Lubrificante 300 mL", 6.5, 6.5, 19.5, False, True),
    ("Silicone Transparente 280 g", 5.2, 5.2, 23.0, False, True),
    ("Selante PU40 400 g", 5.4, 5.4, 24.5, False, True),
    ("Cola PVC Plástico 175 g", 6.5, 6.5, 14.5, False, True),
    ("Rolo Pintura 23 cm c/ Suporte", 28.0, 24.0, 7.5, False, False),
    ("Rolo Espuma 15 cm (3 un)", 22.0, 16.0, 7.0, False, False),
    ("Bandeja Pintura Grande 23 cm", 37.0, 28.0, 7.5, False, False),
    ("Kit Trinchas Pintura (5 un)", 24.0, 14.0, 4.0, False, False),
    ("Lixas Grão 80-220 (25 fls)", 28.0, 23.0, 2.5, False, False),
    ("Joelho PVC 25 mm (20 un)", 22.0, 16.0, 10.0, False, False),
    ("Tê PVC 25 mm (15 un)", 24.0, 16.0, 10.5, False, False),
    ("Registro Esfera 25 mm (4 un)", 18.0, 14.0, 9.0, False, False),
    ("Joelho Esgoto 50 mm (6 un)", 25.0, 18.0, 14.0, False, False),
    ("Sifão Sanfonado Duplo", 28.0, 11.0, 8.0, False, False),
    ("Válvula Escoamento Inox", 12.0, 12.0, 9.5, False, False),
    ("Engate Flexível 40 cm (4 un)", 24.0, 16.0, 5.0, False, False),
    ("Torneira Jardim 1/2 pol", 13.5, 9.5, 5.5, True, False),
    ("Torneira Cozinha Bica Móvel", 26.0, 18.0, 8.5, True, False),
    ("Chuveiro Elétrico 5500W", 22.0, 16.0, 14.5, True, False),
    ("Martelo Unha 27 mm", 33.0, 13.0, 3.8, True, False),
    ("Marreta Oitavada 1 kg", 28.0, 11.5, 5.5, True, False),
    ("Alicate Universal 8 pol", 22.5, 7.5, 2.8, True, False),
    ("Alicate de Corte 6 pol", 18.5, 7.0, 2.5, True, False),
    ("Alicate de Pressão 10 pol", 24.0, 8.5, 3.0, True, False),
    ("Jogo Chaves Fenda (6 pçs)", 29.0, 15.0, 4.0, True, False),
    ("Jogo Chaves Combinadas (12)", 30.0, 19.0, 5.5, True, False),
    ("Chave Inglesa 10 pol", 26.0, 8.0, 2.5, True, False),
    ("Chave Grifo 12 pol", 31.0, 9.0, 3.5, True, False),
    ("Jogo Chaves Allen (9 pçs)", 21.0, 9.0, 2.8, True, False),
    ("Jogo Soquetes 1/2 pol (24)", 34.0, 23.0, 7.5, True, False),
    ("Arco de Serra 12 pol", 42.0, 14.0, 3.0, True, False),
    ("Serrote Profissional 18 pol", 48.0, 14.0, 3.5, True, False),
    ("Trena 5 m com Trava (2 un)", 15.0, 9.0, 5.5, False, False),
    ("Trena Laser Digital 40 m", 16.0, 10.5, 5.0, True, False),
    ("Nível Bolha Alumínio 40 cm", 40.5, 5.5, 2.8, False, False),
    ("Esquadro Carpinteiro 30 cm", 31.0, 16.0, 2.0, False, False),
    ("Espátula Inox 10 cm (3 un)", 22.0, 11.5, 3.5, False, False),
    ("Desempenadeira Aço 12x25 cm", 25.5, 12.5, 8.5, False, False),
    ("Colher de Pedreiro 8 pol", 32.0, 12.0, 8.0, True, False),
    ("Parafusadeira 12V em Maleta", 28.0, 24.0, 9.5, True, False),
    ("Furadeira de Impacto 650W", 31.0, 24.0, 9.0, True, False),
    ("Lixadeira Orbital 200W", 26.0, 15.0, 17.5, True, False),
    ("Serra Tico-Tico 500W", 27.0, 21.0, 9.5, True, False),
    ("Esmerilhadeira 4.1/2 pol", 32.0, 13.0, 11.5, True, False),
    ("Jogo Brocas Misto (15 pçs)", 19.5, 13.0, 3.0, True, False),
    ("Extensão Elétrica 5 m", 22.0, 18.0, 6.5, False, False),
    ("Extensão Carretel 10 m", 24.0, 18.0, 27.5, True, True),
    ("Filtro de Linha 6 Tomadas", 29.0, 9.0, 5.0, False, False),
    ("Rolo Cabo 2,5 mm² (25 m)", 21.0, 21.0, 7.5, True, False),
    ("Disjuntor Bipolar 32A (4 un)", 16.0, 10.0, 8.0, False, False),
    ("Tomada e Interruptor (6 un)", 24.0, 14.0, 9.0, False, False),
    ("Fita Isolante 20 m (10 un)", 16.0, 16.0, 10.5, False, False),
    ("Fita Veda Rosca 50 m (10 un)", 15.0, 12.0, 7.0, False, False),
    ("Fita Crepe 48 mm (4 rolos)", 21.0, 11.0, 11.0, False, False),
    ("Fita Dupla Face 5 m (3 un)", 14.0, 14.0, 8.5, False, False),
    ("Cadeado Latão 50 mm (2 un)", 14.0, 10.5, 4.0, True, False),
    ("Fechadura Externa 40 mm", 22.0, 13.5, 6.5, True, False),
    ("Dobradiça Inox 3.1/2 (6 un)", 15.0, 10.5, 6.0, True, False),
    ("Caixa de Ferramentas 16 pol", 40.5, 21.0, 18.5, False, False),
    ("Multímetro Digital Portátil", 18.0, 11.0, 5.5, True, False),
    ("Óculos Proteção EPI (3 un)", 18.0, 15.0, 7.5, False, False),
    ("Luvas Nitrílicas (6 pares)", 26.0, 16.0, 10.0, False, False),
    ("Máscara PFF2 (caixa 10 un)", 16.5, 14.5, 15.0, False, False),
    ("Pistola Cola Quente 40W", 22.0, 16.0, 5.0, False, False),
    ("Ferro de Solda 60W", 26.0, 8.0, 4.0, False, False),
    ("Lanterna Tática LED", 18.5, 6.5, 6.5, False, False),
    ("Lona Plástica 3x2 m Dobrada", 32.0, 24.0, 4.5, False, False),
)

_ITENS_CASA: tuple[tuple[str, float, float, float, bool, bool], ...] = (
    ("Garrafa Térmica Inox 1 L", 10.5, 10.5, 31.0, True, True),
    ("Garrafa Térmica Pressão 1,8 L", 15.5, 14.5, 33.5, True, True),
    ("Garrafa Térmica 500 mL", 9.0, 9.0, 24.5, True, True),
    ("Garrafa Squeeze 750 mL", 8.2, 8.2, 27.5, False, True),
    ("Garrafa Squeeze 1 L c/ Alça", 8.8, 8.8, 28.0, False, True),
    ("Garrafa Vidro 600 mL Silicone", 7.8, 7.8, 25.5, True, True),
    ("Copo Térmico Inox 473 mL", 9.2, 9.2, 17.5, False, True),
    ("Pote Hermético Vidro 1 L", 20.5, 15.5, 7.5, True, False),
    ("Pote Hermético Vidro 640 mL", 17.5, 13.0, 6.8, True, False),
    ("Kit 3 Potes Vidro com Trava", 22.0, 16.5, 18.0, True, False),
    ("Pote Acrílico Mantimentos 2 L", 11.5, 11.5, 24.0, True, True),
    ("Pote Acrílico Espaguete 1,8 L", 10.5, 10.5, 29.5, True, True),
    ("Kit 5 Potes Polipropileno", 23.0, 16.0, 15.5, False, False),
    ("Organizador Geladeira 4 L", 28.0, 18.0, 11.5, False, False),
    ("Jogo 6 Copos Vidro 350 mL", 23.0, 16.0, 15.0, True, True),
    ("Jogo 6 Taças Vinho 450 mL", 27.0, 19.0, 23.5, True, True),
    ("Jogo 4 Canecas Porcelana", 22.0, 22.0, 11.0, True, False),
    ("Jogo 6 Xícaras Café c/ Pires", 26.0, 19.0, 12.0, True, False),
    ("Jarra Vidro Temperado 1,8 L", 16.0, 13.0, 24.5, True, True),
    ("Jarra Acrílico Suco 2 L", 16.5, 12.5, 25.0, False, True),
    ("Jogo 6 Pratos Rasos 26 cm", 27.5, 27.5, 9.5, True, False),
    ("Jogo 6 Pratos Fundos 22 cm", 23.5, 23.5, 11.0, True, False),
    ("Jogo 6 Bowls Cerâmica 500 mL", 16.5, 16.5, 19.0, True, False),
    ("Travessa Vidro Oval 3,2 L", 36.0, 24.0, 8.5, True, False),
    ("Saladeira Vidro 2,5 L", 24.5, 24.5, 11.5, True, False),
    ("Frigideira Cerâmica 24 cm", 42.0, 25.5, 7.5, False, False),
    ("Panela Caçarola 20 cm", 29.0, 22.0, 14.0, True, False),
    ("Leiteira Antiaderente 1,8 L", 18.0, 15.0, 15.5, False, True),
    ("Chaleira Inox Apito 2,5 L", 22.0, 22.0, 21.0, False, True),
    ("Cafeteira Italiana 6 Xícaras", 15.0, 11.0, 20.5, False, True),
    ("Cafeteira Prensa 800 mL", 14.5, 11.5, 21.5, True, True),
    ("Assadeira Retangular 35x25 cm", 36.5, 26.0, 6.0, False, False),
    ("Forma de Bolo 24 cm", 25.0, 25.0, 9.5, False, False),
    ("Faqueiro Inox 24 Peças", 31.0, 22.0, 5.5, False, False),
    ("Jogo 5 Facas com Suporte", 24.0, 12.5, 32.0, True, True),
    ("Tábua Corte Bambu 38x26 cm", 38.5, 26.5, 2.2, False, False),
    ("Kit 6 Utensílios Silicone", 12.5, 12.5, 33.0, False, True),
    ("Ralador Inox 4 Faces", 11.5, 9.5, 23.5, False, True),
    ("Escorredor Macarrão 24 cm", 26.0, 25.0, 13.0, False, False),
    ("Escorredor Louça Dobrável", 38.0, 29.0, 12.5, False, False),
    ("Porta-Temperos 12 Potes Vidro", 19.0, 19.0, 23.0, True, True),
    ("Moedor Pimenta e Sal (par)", 13.0, 7.0, 21.5, True, True),
    ("Galheteiro Vidro 300 mL (par)", 14.0, 7.5, 26.5, True, True),
    ("Balança Cozinha Digital 10 kg", 24.0, 17.5, 4.5, True, False),
    ("Timer Digital Cozinha (2 un)", 15.0, 10.0, 4.5, False, False),
    ("Organizador Multiuso 15 L", 39.0, 27.0, 18.0, False, False),
    ("Organizador Multiuso 8 L", 32.0, 22.0, 14.5, False, False),
    ("Cesto Trançado 10 L", 34.0, 24.0, 15.5, False, False),
    ("Cesto Dobrável Tecido Linho", 36.0, 26.0, 6.0, False, False),
    ("Organizador Gavetas (8 pçs)", 32.0, 24.0, 7.0, False, False),
    ("Kit 12 Cabides de Veludo", 42.0, 23.0, 7.5, False, False),
    ("Kit 10 Cabides de Madeira", 44.0, 24.0, 12.0, True, False),
    ("Dispensador Detergente Pia", 15.0, 10.5, 19.0, False, True),
    ("Dispensador Sabonete Cerâmica", 9.0, 9.0, 18.5, True, True),
    ("Kit 3 Peças Banheiro Cerâmica", 22.0, 12.0, 19.5, True, True),
    ("Borrifador 500 mL (2 un)", 17.0, 9.5, 25.0, False, True),
    ("Lixeira Inox Pedal 5 L", 21.5, 21.5, 28.0, False, True),
    ("Kit 6 Lâmpadas LED 9W", 19.5, 13.0, 12.5, True, False),
    ("Kit 6 Lâmpadas LED 12W", 20.5, 14.0, 13.5, True, False),
    ("Lâmpada LED Retrô (2 un)", 21.0, 11.0, 15.0, True, False),
    ("Luminária Mesa LED USB", 17.0, 14.0, 34.0, True, True),
    ("Abajur Compacto Cerâmica", 19.0, 19.0, 31.5, True, True),
    ("Relógio de Parede 30 cm", 31.0, 31.0, 5.0, True, False),
    ("Despertador Digital LED", 15.5, 7.5, 8.5, False, False),
    ("Kit 4 Porta-Retratos 15x21", 24.0, 18.0, 8.5, True, False),
    ("Vaso Decorativo Cerâmica 22cm", 13.5, 13.5, 23.0, True, True),
    ("Difusor Aromas 300 mL", 16.5, 16.5, 15.5, True, True),
    ("Jogo 4 Toalhas de Rosto", 32.0, 24.0, 11.0, False, False),
    ("Kit 6 Panos de Prato", 28.0, 21.0, 6.5, False, False),
    ("Tapete Banheiro Microfibra", 40.0, 11.0, 11.0, False, False),
    ("Ferro de Passar a Vapor", 27.5, 12.5, 14.5, True, False),
    ("Vaporizador Portátil Steamer", 18.0, 13.0, 28.5, True, True),
    ("Ventilador de Mesa 30 cm", 34.0, 24.0, 36.0, True, True),
    ("Mini Liquidificador USB", 9.5, 9.5, 24.0, True, True),
    ("Mixer de Mão 400W", 22.0, 14.0, 25.0, True, False),
    ("Sanduicheira Grill Compacta", 25.5, 24.5, 10.5, True, False),
    ("Torradeira Elétrica 2 Fatias", 27.0, 17.0, 18.5, True, False),
    ("Chaleira Elétrica 1,7 L", 21.0, 16.5, 23.5, True, True),
    ("Aspirador Portátil de Mão", 36.0, 13.0, 14.0, True, False),
    ("Balde Retrátil Silicone 10 L", 32.5, 32.5, 6.5, False, False),
    ("Mini Varal Dobrável de Mesa", 35.0, 22.0, 5.5, False, False),
    ("Kit 4 Pilhas AA + Carregador", 18.0, 11.5, 5.5, False, False),
    ("Caixa de Som Bluetooth Mini", 14.0, 9.5, 9.5, True, False),
)


def _construir_catalogo() -> tuple[Produto, ...]:
    grupos: tuple[tuple[CategoriaProduto, tuple[tuple[str, float, float, float, bool, bool], ...]], ...] = (
        ("Escritório e Papelaria", _ITENS_ESCRITORIO),
        ("Material de Construção e Ferramentas", _ITENS_CONSTRUCAO),
        ("Utilidades Domésticas e Casa", _ITENS_CASA),
    )
    produtos: list[Produto] = []
    idx = 1
    for categoria, lista in grupos:
        for nome, comp, larg, alt, fragil_pesado, em_pe in lista:
            tags: list[str] = []
            if fragil_pesado:
                tags.append("frágil/pesado")
            if em_pe:
                tags.append("em pé")
            desc = ", ".join(tags) if tags else "padrão"
            produtos.append(
                Produto(
                    id=f"SKU-{idx:03d}",
                    nome=nome,
                    categoria=categoria,
                    comprimento_cm=comp,
                    largura_cm=larg,
                    altura_cm=alt,
                    fragil_ou_pesado=fragil_pesado,
                    exige_em_pe=em_pe,
                    descricao=desc,
                )
            )
            idx += 1
    return tuple(produtos)


CATALOGO_PADRAO: tuple[Produto, ...] = _construir_catalogo()
CATALOGO_POR_ID: dict[str, Produto] = {p.id: p for p in CATALOGO_PADRAO}


# ---------------------------------------------------------------------------
# Presets realistas de pedidos para demonstração rápida
# ---------------------------------------------------------------------------

PRESETS_PEDIDOS: dict[str, dict[str, int]] = {
    "Pedido Misto Multiutilidades": {
        "SKU-001": 2,  # Resma Papel A4 75g (500 fls)
        "SKU-015": 2,  # Organizador Aramado 6 Div.
        "SKU-100": 3,  # Tinta Spray Preto 400 mL (em pé, 20.5 cm)
        "SKU-168": 2,  # Garrafa Térmica Inox 1 L (frágil, em pé, 31.0 cm)
        "SKU-180": 2,  # Kit 5 Potes Polipropileno
    },
    "Kit Escritório + Casa": {
        "SKU-006": 3,  # Fichário 4 Argolas Capa Dura
        "SKU-023": 4,  # Grampeador Mesa 25 Folhas
        "SKU-040": 5,  # Caderno 10 Matérias 200 fls
        "SKU-171": 3,  # Garrafa Squeeze 750 mL (em pé, 27.5 cm)
        "SKU-214": 2,  # Organizador Multiuso 8 L
    },
    "Carga Pesada Construção": {
        "SKU-085": 4,  # Caixa Parafuso Drywall (1000)
        "SKU-092": 2,  # Lata Tinta Acrílica 3,6 L (em pé, 19.5 cm)
        "SKU-098": 2,  # Aguarrás Mineral 900 mL (em pé, 23.0 cm)
        "SKU-130": 1,  # Jogo Soquetes 1/2 pol (24)
        "SKU-140": 1,  # Parafusadeira 12V em Maleta
    },
    "Pedido Leve Papelaria": {
        "SKU-006": 4,  # Fichário 4 Argolas Capa Dura
        "SKU-039": 6,  # Bloco Adesivo 76x76 (12 un)
        "SKU-040": 6,  # Caderno 10 Matérias 200 fls
        "SKU-009": 4,  # Pasta Sanfonada A4 12 Div.
        "SKU-063": 3,  # Fita Transparente 48mm (6 un)
    },
}

SELECAO_INICIAL_PADRAO: dict[str, int] = dict(PRESETS_PEDIDOS["Pedido Misto Multiutilidades"])


def calcular_restricoes_catalogo(
    quantidades_por_id: Mapping[str, int],
    fator_folga: float = 1.2,
    z_max_m: float | None = None,
    catalogo: Mapping[str, Produto] | None = None,
) -> RestricoesCatalogo:
    """Consolida as restrições físicas do pedido para alimentar a otimização de Cálculo II.

    Calcula:
    - Volume exigido: V = (sum q_i * v_i) * f_folga
    - Altura mínima: z_min = max(h_i) entre os itens selecionados
    - Sinalizadores de reforço estrutural (itens frágeis, pesados ou de construção)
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
            contem_fragil_ou_pesado=False,
            contem_construcao=False,
            itens_frageis_ou_pesados=(),
            itens_exigem_em_pe=(),
            altura_minima_em_pe_m=0.0,
            item_mais_alto_em_pe=None,
            perfil_custo_recomendado="onda_simples",
            z_max_m=z_max_m,
        )

    volume_produtos = sum(item.volume_total_m3 for item in itens_selecionados)
    volume_exigido = volume_produtos * fator_folga
    item_mais_alto = max(itens_selecionados, key=lambda it: it.produto.altura_m).produto
    maior_horizontal = max(
        max(item.produto.comprimento_m, item.produto.largura_m)
        for item in itens_selecionados
    )

    frageis_pesados = tuple(it.produto for it in itens_selecionados if it.produto.fragil_ou_pesado)
    exigem_em_pe = tuple(it.produto for it in itens_selecionados if it.produto.exige_em_pe)
    contem_fragil_ou_pesado = len(frageis_pesados) > 0
    contem_construcao = any(
        it.produto.categoria == "Material de Construção e Ferramentas"
        for it in itens_selecionados
    )

    if exigem_em_pe:
        item_mais_alto_em_pe: Produto | None = max(exigem_em_pe, key=lambda p: p.altura_m)
        altura_minima_em_pe = item_mais_alto_em_pe.altura_m
    else:
        item_mais_alto_em_pe = None
        altura_minima_em_pe = 0.0

    perfil_recomendado: PerfilCustoId = (
        "onda_dupla" if (contem_fragil_ou_pesado or contem_construcao) else "onda_simples"
    )

    return RestricoesCatalogo(
        itens=tuple(itens_selecionados),
        fator_folga=fator_folga,
        volume_produtos_m3=volume_produtos,
        volume_exigido_m3=volume_exigido,
        altura_minima_m=item_mais_alto.altura_m,
        item_mais_alto=item_mais_alto,
        maior_dimensao_horizontal_m=maior_horizontal,
        contem_fragil_ou_pesado=contem_fragil_ou_pesado,
        contem_construcao=contem_construcao,
        itens_frageis_ou_pesados=frageis_pesados,
        itens_exigem_em_pe=exigem_em_pe,
        altura_minima_em_pe_m=altura_minima_em_pe,
        item_mais_alto_em_pe=item_mais_alto_em_pe,
        perfil_custo_recomendado=perfil_recomendado,
        z_max_m=z_max_m,
    )
