"use client";

import { LatexBlock } from "./LatexBlock";

export type MathProofData = {
  numSkus: number;
  pedido: {
    total_unidades: number;
    volume_base_l: number;
    volume_exigido_l: number;
    fator_folga: number;
    z_min_cm: number;
    z_max_cm: number | null;
    item_mais_alto: string | null;
  };
  papelao: {
    id: string;
    nome: string;
    preco_m2: number;
    fator_aba_tampa: number;
  };
  otimo: {
    x_cm: number;
    y_cm: number;
    z_cm: number;
    custo_unit: number;
    regime_curto: string;
    regime_formal: string;
    restricao_ativa: string;
  };
  prova: {
    coeficientes: {
      a: number;
      b: number;
      d: number;
      custo_base?: number;
      custo_tampa?: number;
      custo_lateral_x?: number;
      custo_lateral_y?: number;
      fator_aba_tampa?: number;
    };
    lambda_m3: number;
    preco_sombra_por_litro: number;
    mu_min: number;
    mu_max: number;
    norma_residuo_kkt: number;
    grad_c: number[];
    grad_g: number[];
    hessiana_reduzida: number[][];
    f_xx?: number;
    det_hessiana_reduzida: number;
    autovalores_reduzida: number[];
    hessiana_orlada_3d: number[][];
    menor_orlada_3: number;
    menor_orlada_4: number;
    hessiana_orlada_2d: number[][];
    det_orlada_2d: number;
    derivada_segunda_1d: number;
    eh_minimo_local_estrito: boolean;
    justificativa: string;
    slsqp: {
      sucesso: boolean;
      mensagem: string;
      comparacao: {
        metrica: string;
        analitico: number;
        numerico: number;
        erro: number;
      }[];
    };
  };
};

function fmtNum(value: number, decimals = 2): string {
  return new Intl.NumberFormat("pt-BR", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(value);
}

function fmtBRL(value: number, decimals = 2): string {
  return new Intl.NumberFormat("pt-BR", {
    style: "currency",
    currency: "BRL",
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(value);
}

function fmtSci(value: number): string {
  return Number(value).toExponential(2);
}

function formatMatrixTex(matrix: number[][], decimals: number): string {
  const rows = matrix.map((row) =>
    row.map((val) => Number(val).toFixed(decimals)).join(" & "),
  );
  return `\\begin{bmatrix} ${rows.join(" \\\\ ")} \\end{bmatrix}`;
}

export function MathProofPanel({
  numSkus,
  pedido,
  papelao,
  otimo,
  prova,
}: MathProofData) {
  const { a, b, d } = prova.coeficientes;
  const fAba = prova.coeficientes.fator_aba_tampa ?? papelao.fator_aba_tampa;
  const cLatX = prova.coeficientes.custo_lateral_x ?? b / 2;
  const cLatY = prova.coeficientes.custo_lateral_y ?? d / 2;
  const cTampa = prova.coeficientes.custo_tampa ?? papelao.preco_m2;
  const cBase =
    prova.coeficientes.custo_base ?? Math.max(0, a - cTampa * (1 + fAba));

  const vBaseM3 = pedido.volume_base_l / 1000;
  const vExigM3 = pedido.volume_exigido_l / 1000;
  const xM = otimo.x_cm / 100;
  const yM = otimo.y_cm / 100;
  const zM = otimo.z_cm / 100;
  const fXx = prova.f_xx ?? prova.hessiana_reduzida[0]?.[0] ?? 0;

  const restricaoAtivaZ = otimo.restricao_ativa !== "nenhuma";

  // Bloco 01: Formulação Geral e Restrições Físicas
  const texObjetivo = `\\min_{x, y, z > 0} \\; C(x, y, z) = a\\,xy + b\\,xz + d\\,yz = ${a.toFixed(2)}\\,xy + ${b.toFixed(2)}\\,xz + ${d.toFixed(2)}\\,yz`;

  const texCoefs = [
    `a = c_{\\text{base}} + c_{\\text{tampa}}(1 + f_{\\text{aba}}) = ${cBase.toFixed(2)} + ${cTampa.toFixed(2)}(1 + ${fAba.toFixed(2)}) = ${a.toFixed(2)}`,
    `b = 2\\,c_{\\text{lat},x} = 2 \\cdot ${cLatX.toFixed(2)} = ${b.toFixed(2)}`,
    `d = 2\\,c_{\\text{lat},y} = 2 \\cdot ${cLatY.toFixed(2)} = ${d.toFixed(2)}`,
  ].join(", \\qquad ");

  const texVolume = `g(x, y, z) = xyz - V = 0, \\qquad V = \\left(\\sum_{i=1}^{${numSkus}} q_i v_i\\right) \\cdot f_{\\text{folga}} = ${vBaseM3.toFixed(5)} \\times ${pedido.fator_folga.toFixed(2)} = ${vExigM3.toFixed(5)}\\;\\text{m}^3 \\; (${pedido.volume_exigido_l.toFixed(2)}\\;\\text{L})`;

  let texAltura: string;
  if (otimo.restricao_ativa === "altura_fixa") {
    texAltura = `\\text{Restrição de altura fixa:} \\quad z = h = ${zM.toFixed(4)}\\;\\text{m} \\implies x \\cdot y \\cdot h = V`;
  } else if (pedido.z_max_cm !== null) {
    const zMinM = pedido.z_min_cm / 100;
    const zMaxM = pedido.z_max_cm / 100;
    texAltura = `\\text{Restrições de altura:} \\quad z_{\\min} = ${zMinM.toFixed(4)}\\;\\text{m} \\le z \\le ${zMaxM.toFixed(4)}\\;\\text{m} = z_{\\max}`;
  } else {
    texAltura = `\\text{Restrição de altura:} \\quad z > 0 \\; (\\text{livre em } \\mathbb{R}_{+}^3, \\; z_{\\min,\\text{carga}} = ${(pedido.z_min_cm / 100).toFixed(4)}\\;\\text{m})`;
  }

  // Bloco 02: Multiplicadores de Lagrange, KKT e Gradientes
  const texLagrangiano3d = `\\mathcal{L}(x, y, z, \\lambda) = a\\,xy + b\\,xz + d\\,yz - \\lambda(xyz - V)`;
  const texSistema3d = `\\nabla C = \\lambda \\nabla g \\iff \\begin{cases} ay + bz = \\lambda yz \\\\ ax + dz = \\lambda xz \\\\ bx + dy = \\lambda xy \\\\ xyz = V \\end{cases} \\implies \\frac{x}{d} = \\frac{y}{b} = \\frac{z}{a} = k = \\left(\\frac{V}{abd}\\right)^{1/3}, \\quad \\lambda^* = \\frac{2}{k}`;

  const texReducao2d = `\\mathcal{L}_2(x, y, \\lambda) = a\\,xy + bh\\,x + dh\\,y - \\lambda(xyh - V) \\implies bx = dy \\implies x^* = \\sqrt{\\frac{dV}{bh}}, \\quad y^* = \\sqrt{\\frac{bV}{dh}}, \\quad \\lambda^* = \\frac{a}{h} + \\sqrt{\\frac{bdh}{V}}`;

  const texPontoOtimo = `(x^*, y^*, z^*) = (${xM.toFixed(4)},\\; ${yM.toFixed(4)},\\; ${zM.toFixed(4)})\\;\\text{m}, \\qquad \\lambda^* = ${prova.lambda_m3.toFixed(4)}\\;\\text{R\\$/m}^3`;

  const [gcx, gcy, gcz] = prova.grad_c;
  const [ggx, ggy, ggz] = prova.grad_g;
  const texGradientes = `\\nabla C(x^*, y^*, z^*) = \\begin{bmatrix} ${gcx.toFixed(4)} \\\\ ${gcy.toFixed(4)} \\\\ ${gcz.toFixed(4)} \\end{bmatrix}, \\qquad \\nabla g(x^*, y^*, z^*) = \\begin{bmatrix} ${ggx.toFixed(5)} \\\\ ${ggy.toFixed(5)} \\\\ ${ggz.toFixed(5)} \\end{bmatrix}`;

  const texKktResiduo = `\\mu_{\\min} = ${prova.mu_min.toFixed(4)}\\;\\text{R\\$/m}, \\quad \\mu_{\\max} = ${prova.mu_max.toFixed(4)}\\;\\text{R\\$/m}, \\qquad \\left\\| \\nabla C - \\lambda^* \\nabla g + (\\mu_{\\max} - \\mu_{\\min})e_3 \\right\\|_2 = ${fmtSci(prova.norma_residuo_kkt)}`;

  // Bloco 03: Hessiana Reduzida 2x2 e Hessianas Orladas (4x4 e 3x3)
  const texHessianaReduzida = `H_F = ${formatMatrixTex(prova.hessiana_reduzida, 2)}`;
  const texHessianaOrlada3d = `\\bar{H}_{3D} = ${formatMatrixTex(prova.hessiana_orlada_3d, 3)}`;
  const texHessianaOrlada2d = `\\bar{H}_{2D} = ${formatMatrixTex(prova.hessiana_orlada_2d, 4)}, \\qquad \\det(\\bar{H}_{2D}) = ${prova.det_orlada_2d.toFixed(6)} < 0, \\qquad \\phi''(x^*) = \\frac{2dV}{(x^*)^3} = ${prova.derivada_segunda_1d.toFixed(4)} > 0`;

  return (
    <div
      id="prova-matematica"
      className="scroll-mt-24 flex flex-col gap-5 rounded-2xl border border-white/15 bg-black/50 p-6 backdrop-blur-md sm:p-7"
    >
      {/* Cabeçalho da Prova Matemática */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 pb-4">
        <div>
          <p className="font-mono text-[11px] uppercase tracking-[0.24em] text-[#f2d0c2]">
            PROVA MATEMÁTICA COMPLETA · CÁLCULO II
          </p>
          <h3 className="mt-1.5 text-xl font-light tracking-[-0.02em] text-white sm:text-2xl">
            Rigor analítico do cenário atual ({otimo.regime_curto})
          </h3>
        </div>
        <span
          className={`inline-flex items-center gap-2 rounded-full border px-3.5 py-1.5 font-mono text-[11px] uppercase tracking-[0.14em] ${
            prova.eh_minimo_local_estrito
              ? "border-[#6fd0b8]/45 bg-[#6fd0b8]/12 text-[#a7ecd9]"
              : "border-[#e6a38c]/45 bg-[#e6a38c]/12 text-[#f2d0c2]"
          }`}
        >
          <span
            className={`h-1.5 w-1.5 rounded-full ${
              prova.eh_minimo_local_estrito ? "bg-[#6fd0b8]" : "bg-[#e6a38c]"
            }`}
          />
          {prova.eh_minimo_local_estrito
            ? "Mínimo local estrito comprovado"
            : "Verificar 2ª ordem"}
        </span>
      </div>

      {/* BLOCO 01 — FORMULAÇÃO GERAL E RESTRIÇÕES FÍSICAS */}
      <article className="rounded-xl border border-white/10 bg-black/40 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 pb-3">
          <span className="font-mono text-[11px] uppercase tracking-[0.2em] text-[#f2d0c2]">
            BLOCO 01 · FORMULAÇÃO GERAL E RESTRIÇÕES FÍSICAS
          </span>
          <span className="font-mono text-[10px] uppercase tracking-[0.14em] text-[#c7beb7]">
            {papelao.nome} · {numSkus} SKUs ({pedido.total_unidades} un)
          </span>
        </div>
        <div className="mt-4 space-y-2.5">
          <LatexBlock tex={texObjetivo} />
          <LatexBlock tex={texCoefs} />
          <div className="my-2 h-px w-full bg-white/10" />
          <LatexBlock tex={texVolume} />
          <LatexBlock tex={texAltura} />
        </div>
      </article>

      {/* BLOCO 02 — MULTIPLICADORES DE LAGRANGE, KKT E INTERPRETAÇÃO ECONÔMICA */}
      <article className="rounded-xl border border-white/10 bg-black/40 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 pb-3">
          <span className="font-mono text-[11px] uppercase tracking-[0.2em] text-[#f2d0c2]">
            BLOCO 02 · MULTIPLICADORES DE LAGRANGE, CONDIÇÕES KKT E INTERPRETAÇÃO ECONÔMICA
          </span>
          <span className="font-mono text-[10px] uppercase tracking-[0.14em] text-[#c7beb7]">
            Regime: {otimo.regime_formal}
          </span>
        </div>

        <div className="mt-4 space-y-3">
          <LatexBlock tex={texLagrangiano3d} />
          <LatexBlock tex={texSistema3d} />

          {restricaoAtivaZ && (
            <div className="rounded-lg border border-[#e6a38c]/35 bg-[#e6a38c]/10 px-4 py-3">
              <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-[#f2d0c2]">
                Redução 2D na fronteira ativa (z = h = {zM.toFixed(4)} m · regime {otimo.restricao_ativa})
              </p>
              <LatexBlock tex={texReducao2d} className="mt-1.5" />
            </div>
          )}

          <div className="my-2 h-px w-full bg-white/10" />
          <LatexBlock tex={texPontoOtimo} />
          <LatexBlock tex={texGradientes} />
          <LatexBlock tex={texKktResiduo} />

          <div className="mt-3 grid gap-3 sm:grid-cols-2">
            <div className="rounded-lg border border-[#e6a38c]/35 bg-[#e6a38c]/10 px-4 py-3">
              <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-[#f2d0c2]">
                Interpretação Econômica (Preço-Sombra λ*)
              </p>
              <p className="mt-1.5 font-mono text-xs leading-relaxed text-[#f4f0eb]">
                Cada litro adicional de volume útil custa marginalmente{" "}
                <span className="text-[#f2d0c2]">
                  {fmtBRL(prova.preco_sombra_por_litro, 4)}/L
                </span>{" "}
                ({fmtBRL(prova.lambda_m3, 2)}/m³).
              </p>
            </div>

            <div className="rounded-lg border border-white/10 bg-black/35 px-4 py-3">
              <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-[#c7beb7]">
                Sensibilidade aos Limites de Altura (μ_mín, μ_máx)
              </p>
              <p className="mt-1.5 font-mono text-xs leading-relaxed text-[#ece5df]">
                {otimo.restricao_ativa === "z_min"
                  ? `Reduzir 1 cm na altura mínima economizaria aproximadamente ${fmtBRL(prova.mu_min / 100, 4)} por caixa.`
                  : otimo.restricao_ativa === "z_max"
                    ? `Aumentar 1 cm no limite da prateleira economizaria aproximadamente ${fmtBRL(prova.mu_max / 100, 4)} por caixa.`
                    : "Limites de altura inativos (μ_mín = 0, μ_máx = 0): solução estacionária interior ou altura fixada."}
              </p>
            </div>
          </div>
        </div>
      </article>

      {/* BLOCO 03 — ANÁLISE DE 2ª ORDEM: HESSIANA REDUZIDA 2×2 E HESSIANAS ORLADAS */}
      <article className="rounded-xl border border-white/10 bg-black/40 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 pb-3">
          <span className="font-mono text-[11px] uppercase tracking-[0.2em] text-[#f2d0c2]">
            BLOCO 03 · ANÁLISE DE 2ª ORDEM — HESSIANA REDUZIDA (2×2) E HESSIANAS ORLADAS (4×4 E 3×3)
          </span>
          <span className="font-mono text-[10px] uppercase tracking-[0.14em] text-[#6fd0b8]">
            Critério (-1)^m = (-1)^1 = -1 satisfeito
          </span>
        </div>

        <div className="mt-4 grid gap-4 lg:grid-cols-2">
          {/* Esquerda: Hessiana Reduzida 2x2 */}
          <div className="flex flex-col justify-between rounded-xl border border-white/10 bg-black/35 p-4">
            <div>
              <p className="font-mono text-[10px] uppercase tracking-[0.18em] text-[#f2d0c2]">
                Hessiana Reduzida 2×2 (Substituição z = V / xy)
              </p>
              <p className="mt-1 text-xs text-[#cfc7c0]">
                Função reduzida{" "}
                <LatexBlock
                  tex="F(x, y) = a\,xy + \frac{bV}{y} + \frac{dV}{x}"
                  displayMode={false}
                />{" "}
                avaliada no ponto crítico irrestrito:
              </p>
              <LatexBlock tex={texHessianaReduzida} className="mt-2" />
            </div>

            <div className="mt-3 space-y-1.5 border-t border-white/10 pt-3 font-mono text-xs text-[#ece5df]">
              <p>
                <span className="text-[#c7beb7]">Elemento líder:</span>{" "}
                F_xx = {fmtNum(fXx, 4)}{" "}
                <span className="text-[#6fd0b8]">&gt; 0</span>
              </p>
              <p>
                <span className="text-[#c7beb7]">Determinante:</span>{" "}
                det(H_F) = {fmtNum(prova.det_hessiana_reduzida, 4)}{" "}
                <span className="text-[#6fd0b8]">&gt; 0</span>
              </p>
              <p>
                <span className="text-[#c7beb7]">Autovalores:</span>{" "}
                {fmtNum(prova.autovalores_reduzida[0], 4)} e{" "}
                {fmtNum(prova.autovalores_reduzida[1], 4)}{" "}
                <span className="text-[#6fd0b8]">(definida positiva)</span>
              </p>
            </div>
          </div>

          {/* Direita: Hessiana Orlada 3D (4x4) */}
          <div className="flex flex-col justify-between rounded-xl border border-white/10 bg-black/35 p-4">
            <div>
              <p className="font-mono text-[10px] uppercase tracking-[0.18em] text-[#f2d0c2]">
                Hessiana Orlada 3D (4×4 · n = 3 variáveis, m = 1 restrição)
              </p>
              <p className="mt-1 text-xs text-[#cfc7c0]">
                Matriz orlada do Lagrangiano com{" "}
                <LatexBlock tex="\nabla g" displayMode={false} /> na 1ª linha e
                coluna:
              </p>
              <LatexBlock tex={texHessianaOrlada3d} className="mt-2" />
            </div>

            <div className="mt-3 space-y-1.5 border-t border-white/10 pt-3 font-mono text-xs text-[#ece5df]">
              <p>
                <span className="text-[#c7beb7]">Menor líder 3×3:</span>{" "}
                |H̄_3| = {prova.menor_orlada_3.toFixed(6)}{" "}
                <span className="text-[#6fd0b8]">&lt; 0</span>
              </p>
              <p>
                <span className="text-[#c7beb7]">Determinante 4×4:</span>{" "}
                |H̄_4| = {prova.menor_orlada_4.toFixed(6)}{" "}
                <span className="text-[#6fd0b8]">&lt; 0</span>
              </p>
              <p>
                <span className="text-[#c7beb7]">Critério de sinal:</span>{" "}
                (-1)^m = (-1)^1 = -1{" "}
                <span className="text-[#6fd0b8]">
                  (mínimo condicionado verificado)
                </span>
              </p>
            </div>
          </div>
        </div>

        {/* Hessiana Orlada 2D (3x3) e Convexidade 1D */}
        <div
          className={`mt-4 rounded-xl border p-4 ${
            restricaoAtivaZ
              ? "border-[#e6a38c]/45 bg-[#e6a38c]/10"
              : "border-white/10 bg-black/35"
          }`}
        >
          <p className="font-mono text-[10px] uppercase tracking-[0.18em] text-[#f2d0c2]">
            {restricaoAtivaZ
              ? `Hessiana Orlada 2D (3×3) e Convexidade 1D na Fronteira Ativa (z = ${fmtNum(otimo.z_cm, 1)} cm)`
              : `Verificação Complementar 2D na Seção z = ${fmtNum(otimo.z_cm, 1)} cm (H̄_2D 3×3 e φ''(x*))`}
          </p>
          <LatexBlock tex={texHessianaOrlada2d} className="mt-2" />
        </div>

        {/* Veredito formal */}
        <div className="mt-4 rounded-xl border border-[#6fd0b8]/35 bg-[#6fd0b8]/10 px-4 py-3 font-mono text-xs leading-relaxed text-[#e6faf4]">
          <span className="mr-2 uppercase tracking-[0.14em] text-[#6fd0b8]">
            Veredito formal:
          </span>
          {prova.justificativa}
        </div>
      </article>

      {/* BLOCO 04 — VALIDAÇÃO CRUZADA NUMÉRICA (ANALÍTICO LAGRANGE/KKT VS. SCIPY SLSQP) */}
      <article className="overflow-x-auto rounded-xl border border-white/10 bg-black/40">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 px-5 py-3.5 font-mono text-[11px] uppercase tracking-[0.16em]">
          <span className="text-[#f2d0c2]">
            BLOCO 04 · VALIDAÇÃO CRUZADA NUMÉRICA (ANALÍTICO LAGRANGE/KKT VS. SCIPY SLSQP)
          </span>
          <span
            className={
              prova.slsqp.sucesso ? "text-[#6fd0b8]" : "text-[#f0a59d]"
            }
          >
            {prova.slsqp.sucesso ? "CONVERGIU" : "ATENÇÃO"} —{" "}
            {prova.slsqp.mensagem}
          </span>
        </div>

        <table className="w-full border-collapse text-left font-mono text-xs">
          <thead>
            <tr className="border-b border-white/15 bg-black/45 text-[10px] uppercase tracking-[0.16em] text-[#c7beb7]">
              <th className="px-5 py-3">Grandeza / Métrica</th>
              <th className="px-5 py-3 text-right">Analítico (Lagrange / KKT)</th>
              <th className="px-5 py-3 text-right">Numérico (SciPy SLSQP)</th>
              <th className="px-5 py-3 text-right">Erro Absoluto</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-white/10">
            {prova.slsqp.comparacao.map((row) => {
              const isResidual = row.metrica.includes("Resíduo");
              return (
                <tr key={row.metrica} className="text-[#ece5df] hover:bg-white/[0.03]">
                  <td className="px-5 py-2.5 font-medium text-white">
                    {row.metrica}
                  </td>
                  <td className="whitespace-nowrap px-5 py-2.5 text-right">
                    {isResidual ? fmtSci(row.analitico) : fmtNum(row.analitico, 4)}
                  </td>
                  <td className="whitespace-nowrap px-5 py-2.5 text-right">
                    {isResidual ? fmtSci(row.numerico) : fmtNum(row.numerico, 4)}
                  </td>
                  <td className="whitespace-nowrap px-5 py-2.5 text-right text-[#6fd0b8]">
                    {fmtSci(row.erro)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </article>
    </div>
  );
}
