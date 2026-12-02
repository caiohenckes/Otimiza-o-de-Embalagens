# CAIXA ÓTIMA — Otimização de Embalagens (Cálculo II)

Sistema de engenharia e Cálculo II aplicado à minimização de custo de embalagens retangulares fechadas para uma loja de multiutilidades (250 SKUs distribuídos entre **Escritório e Papelaria**, **Material de Construção e Ferramentas** e **Utilidades Domésticas e Casa**).

## 1. Visão Geral e Separação de Responsabilidades

O projeto separa estritamente a camada de negócio/logística do pedido da camada de otimização contínua de Cálculo II:

1. **Pré-processamento físico do pedido (`catalogo_produtos.py`):**
   - Gerencia o catálogo de **250 SKUs únicos** (`SKU-001` a `SKU-250`) com nomes curtos (até 32 caracteres), dimensões reais em centímetros, volume unitário em litros/$\text{m}^3$, indicador de fragilidade/peso (`fragil_ou_pesado`) e exigência de posição vertical (`exige_em_pe`).
   - Permite montar pedidos com múltiplas quantidades, editar ou remover itens individualmente, aplicar presets realistas e ajustar o fator de folga interna $f_{\text{folga}} \in [1{,}00,\; 2{,}00]$.
   - Consolida as restrições físicas enviadas ao otimizador: volume exigido $V = \left(\sum_i q_i v_i\right) \cdot f_{\text{folga}}$, altura mínima $z_{\min} = \max_i(h_i)$ e recomendação de reforço de papelão ondulado.

2. **Núcleo matemático de otimização contínua (`otimizacao_embalagem.py`):**
   - Recebe $(V, z_{\min}, z_{\max}, h)$ e a estrutura de custos por face, resolvendo exatamente a minimização contínua do custo total por Multiplicadores de Lagrange e condições KKT, provando o mínimo local estrito por derivadas de 2ª ordem e validando numericamente com `scipy.optimize.minimize(..., method="SLSQP")`.

---

## 2. Fundamentação Matemática (Cálculo II)

### Função objetivo generalizada
Para uma caixa fechada de dimensões $x$ (comprimento), $y$ (largura) e $z$ (altura), considerando custos diferenciados por face e eventual aba extra na tampa ($f_{\text{aba}}$):

$$C(x, y, z) = a\,xy + b\,xz + d\,yz$$

com:
- $a = c_{\text{base}} + c_{\text{tampa}}(1 + f_{\text{aba}})$ (área horizontal $xy$);
- $b = 2\,c_{\text{lat},x}$ (faces frente e fundo, $2xz$);
- $d = 2\,c_{\text{lat},y}$ (faces esquerda e direita, $2yz$).

No caso uniforme ($a = b = d = 2c$), recupera-se o modelo clássico $C(x,y,z) = 2c(xy + xz + yz)$.

### Restrições
- **Volume útil obrigatório:** $g(x, y, z) = xyz - V = 0$
- **Limites de altura ($z$):**
  - **Livre 3D:** $z > 0$ sem limite ativo;
  - **Intervalo (itens + prateleira):** $z_{\min} \le z \le z_{\max}$;
  - **Altura fixa:** $z = h \implies x \cdot y \cdot h = V$.

### Multiplicadores de Lagrange e Condições KKT
- **Regime 3D irrestrito:** $\nabla C = \lambda \nabla g$ conduz a:
  $$\frac{x}{d} = \frac{y}{b} = \frac{z}{a} = k = \left(\frac{V}{abd}\right)^{1/3}, \qquad \lambda^* = \frac{2}{k}$$
- **Regime na fronteira ativa ou altura fixa ($z = h$):** o sistema reduz-se a Lagrange 2D em $(x, y)$:
  $$x^* = \sqrt{\frac{dV}{bh}}, \qquad y^* = \sqrt{\frac{bV}{dh}}, \qquad \lambda^* = \frac{a}{h} + \sqrt{\frac{bdh}{V}}$$
- **Interpretação econômica e resíduo KKT:**
  - $\lambda^*$ (R\$/$\text{m}^3$, ou $\lambda^*/1000$ em R\$/L) representa o custo marginal por unidade adicional de volume;
  - $\mu_{\min}$ e $\mu_{\max}$ (R\$/m) quantificam o custo marginal dos limites de altura;
  - Verifica-se numericamente a estacionariedade via $\|\nabla C - \lambda^* \nabla g + (\mu_{\max} - \mu_{\min})e_3\|_2 \approx 0$.

### Análise de 2ª Ordem e Validação Numérica
- **Hessiana Reduzida ($2\times 2$):** substituindo $z = V/(xy)$ em $C$, obtém-se $F(x,y) = axy + bV/y + dV/x$, verificando o critério de Sylvester ($F_{xx} > 0$, $\det(H_F) > 0$) e autovalores positivos.
- **Hessiana Orlada 3D ($4\times 4$):** para $n = 3$ variáveis e $m = 1$ restrição, confirma-se mínimo local estrito com menores principais líderes $|\bar{H}_3| < 0$ e $|\bar{H}_4| < 0$ (sinal $(-1)^m = -1$).
- **Hessiana Orlada 2D ($3\times 3$) e convexidade 1D na fronteira $z = h$:** confirma-se $\det(\bar{H}_{2D}) < 0$ e $\phi''(x^*) = 2dV/(x^*)^3 > 0$.
- **Validação independente (`SLSQP`):** `scipy.optimize.minimize(..., method="SLSQP", options={"ftol": 1e-12})` resolve o mesmo problema de forma independente para comparação linha a linha com o resultado analítico.

---

## 3. Custos de Papelão de Mercado (Brasil)

| Perfil | Referência ($\text{R\$/m}^2$) | Estrutura de custo | Indicação |
| :--- | :--- | :--- | :--- |
| **Onda Simples (Padrão)** | R\$ 6,50/$\text{m}^2$ | Uniforme em todas as faces | Pedidos leves sem itens frágeis ou de construção |
| **Onda Dupla (Reforçado)** | ~R\$ 11,80/$\text{m}^2$ | Base R\$ 13,20, tampa R\$ 11,80 (+15% aba), laterais R\$ 11,80 | Recomendado automaticamente para itens frágeis/pesados ou construção |
| **Tripla Onda (Pesado)** | ~R\$ 18,50/$\text{m}^2$ | Base R\$ 20,50, tampa R\$ 18,50 (+15% aba), laterais R\$ 18,50 | Carga pesada industrial / exportação |

---

## 4. Arquitetura Atual do Repositório

| Arquivo | Responsabilidade |
| :--- | :--- |
| `otimizacao_embalagem.py` | Núcleo matemático e numérico de Cálculo II (`ParametrosCusto`, áreas, gradientes, Hessiana Reduzida, Hessianas Orladas 3D/2D, `resolver_otimizacao_analitica`, `resolver_otimizacao_numerica`, funções legadas e script CLI com geração de gráficos estáticos). |
| `catalogo_produtos.py` | Catálogo de 250 SKUs únicos (84 Escritório, 83 Construção, 83 Casa) com nomes $\le 32$ caracteres, presets de pedidos (`PRESETS_PEDIDOS`), perfis de papelão (`PERFIS_CUSTO_MERCADO`) e `calcular_restricoes_catalogo`. |
| `api_servidor.py` | Servidor FastAPI que serve `frontend/` em `/` e expõe `GET /api/catalogo` e `POST /api/otimizar` conectados diretamente aos módulos Python reais. |
| `frontend/index.html` | Dashboard web neo-brutalista (HTML + Tailwind CSS + SVG + KaTeX) com 5 módulos (`Otimização`, `Catálogo 250`, `Sensibilidade`, `Prova Lagrange`, `Logística`), edição/remoção individual de itens, controle de `shelfMax` e alternância `Modo Claro` / `Modo Escuro`. |
| `app_embalagem.py` | Interface interativa alternativa em Streamlit (tema industrial papelão kraft `caixa/ótima`, 3 abas, edição por linha, projeção 3D Matplotlib e alternância `Modo Claro` / `Modo Escuro`). |
| `tests/test_otimizacao.py` | Suíte `unittest` validando os 250 SKUs, limite de caracteres dos nomes, presets, acionamento de reforço estrutural, Lagrange/KKT, Hessianas, casos inviáveis e concordância com `SLSQP`. |
| `resumo_projeto_embalagem.pdf` | Documento técnico-matemático consolidado do projeto em formato PDF para apresentação e relatório. |

---

## 5. Como Executar e Rodar os Testes

Todos os comandos devem ser executados na raiz do repositório (`/home/caio/2o periodo/calculo2-embalagem`). Recomenda-se utilizar o ambiente virtual `.venv` do projeto (ou ativá-lo antes com `source .venv/bin/activate`).

### Suíte de testes unitários
```bash
python3 -m unittest discover -s tests
```
*(Com o ambiente virtual do projeto: `.venv/bin/python -m unittest discover -s tests -v`.)*

### Dashboard Web (FastAPI + Front-end HTML/Tailwind/KaTeX)
```bash
.venv/bin/uvicorn api_servidor:app --host 127.0.0.1 --port 8000 --reload
```
Acesse no navegador: `http://127.0.0.1:8000`

### Interface Streamlit (`app_embalagem.py`)
```bash
.venv/bin/streamlit run app_embalagem.py
```
Acesse no navegador: `http://localhost:8501`

### Execução direta via terminal (modelo clássico + catálogo + PNGs)
```bash
.venv/bin/python otimizacao_embalagem.py
```
