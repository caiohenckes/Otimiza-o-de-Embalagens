import { DayNightSpotlight } from "./components/DayNightSpotlight";
import { OptimizationSolver } from "./components/OptimizationSolver";

const modelCards = [
  {
    index: "01",
    title: "Função Objetivo",
    description:
      "Modelagem da área superficial total C(x, y, z) ponderada pelo custo por metro quadrado de material.",
  },
  {
    index: "02",
    title: "Multiplicadores de Lagrange",
    description:
      "Resolução do sistema ∇C = λ∇g para encontrar pontos estacionários sobre a superfície de volume constante.",
  },
  {
    index: "03",
    title: "Restrições de Fronteira",
    description: (
      <>
        Análise de viabilidade quando a altura ótima excede o limite operacional{" "}
        <span className="font-mono text-[#f4f0eb]">
          z<sub className="relative top-[0.2em] text-[0.72em]">máx</sub>
        </span>
        , reduzindo o problema para a borda.
      </>
    ),
  },
];

const analyticalModules = [
  {
    code: "MOD. 01",
    title: "Matriz Hessiana",
    description:
      "Cálculo das derivadas parciais de segunda ordem para garantir que a forma quadrática seja definida positiva no ponto crítico.",
  },
  {
    code: "MOD. 02",
    title: "Hessiana Orlada",
    description:
      "Aplicação dos menores principais líderes da matriz orlada para classificar extremos condicionados sob restrições de igualdade.",
  },
  {
    code: "MOD. 03",
    title: "Otimização Numérica",
    description:
      "Validação computacional via SLSQP preparada para integração direta com catálogos de itens e restrições dinâmicas.",
  },
];

export default function Home() {
  return (
    <div className="relative isolate min-h-screen flex flex-col bg-transparent text-[#f4f0eb] overflow-x-clip">
      {/* Full-screen fixed interactive day-to-night warehouse background */}
      <DayNightSpotlight
        baseSrc="/images/warehouse-day.jpg"
        revealSrc="/images/warehouse-night.jpg"
        baseAlt="Pátio logístico diurno com revelação noturna interativa acompanhando o cursor"
        width={1024}
        height={571}
        radius={260}
      />

      {/* Translucent glassmorphic navbar */}
      <header className="sticky top-0 z-30 w-full border-b border-white/15 bg-black/45 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-6 sm:px-8">
          <a
            href="#inicio"
            className="group inline-flex items-center gap-3 focus:outline-none"
          >
            <span className="relative flex h-2.5 w-2.5 items-center justify-center">
              <span className="absolute inline-flex h-full w-full rounded-full bg-[#e6a38c]/40 transition-transform duration-500 group-hover:scale-150" />
              <span className="relative inline-flex h-1.5 w-1.5 rounded-full bg-[#e6a38c]" />
            </span>
            <span className="font-mono text-xs uppercase tracking-[0.28em] text-[#f4f0eb] transition-colors group-hover:text-white">
              OPTIMIZATION
            </span>
          </a>

          <nav
            aria-label="Navegação principal"
            className="flex items-center gap-5 sm:gap-8 font-mono text-[11px] sm:text-xs uppercase tracking-[0.18em] text-[#e5ded8]/85"
          >
            <a
              href="#modelo"
              className="transition-colors duration-300 hover:text-white"
            >
              MODELO
            </a>
            <a
              href="#fundamentos"
              className="transition-colors duration-300 hover:text-white"
            >
              FUNDAMENTOS
            </a>
            <a
              href="#solver"
              className="transition-colors duration-300 hover:text-white"
            >
              SOLVER
            </a>
            <a
              href="#prova-matematica"
              className="transition-colors duration-300 hover:text-white"
            >
              PROVA
            </a>
          </nav>
        </div>
      </header>

      <main id="inicio" className="relative z-10 flex flex-1 flex-col">
        {/* Full-viewport Hero over interactive background */}
        <section className="mx-auto flex w-full max-w-6xl flex-1 flex-col justify-between px-6 pt-16 pb-10 sm:px-8 sm:pt-24 lg:min-h-[calc(100svh-4rem)] lg:pt-28 lg:pb-12">
          <div className="my-auto max-w-3xl">
            <div className="mb-6 inline-flex items-center rounded-full border border-white/15 bg-black/45 px-4 py-1.5 backdrop-blur-md">
              <span className="font-mono text-[11px] uppercase tracking-[0.22em] text-[#f2d0c2]">
                — OTIMIZAÇÃO RESTRITA &amp; CÁLCULO II
              </span>
            </div>

            <h1 className="text-4xl font-light leading-[1.05] tracking-[-0.035em] text-white drop-shadow-[0_4px_28px_rgba(0,0,0,0.65)] sm:text-6xl lg:text-[4.25rem]">
              Otimização é liberdade
            </h1>

            <p className="mt-6 max-w-2xl text-base font-normal leading-relaxed text-[#f1ece7] drop-shadow-[0_2px_16px_rgba(0,0,0,0.75)] sm:text-lg sm:leading-[1.7]">
              Minimização de área superficial e custo de material sob restrições
              reais de volume e altura logística.
            </p>

            {/* Primary & Secondary CTAs */}
            <div className="mt-9 flex w-full flex-col gap-3.5 sm:w-auto sm:flex-row sm:items-center">
              <a
                href="#modelo"
                className="group inline-flex items-center justify-center gap-2 rounded-full bg-[#f4ece6] px-6 py-3.5 text-sm font-medium tracking-[-0.01em] text-[#0c0a0d] shadow-[0_12px_36px_-10px_rgba(0,0,0,0.65)] transition-all duration-300 hover:bg-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#e6a38c]"
              >
                <span>Explorar Modelo</span>
                <span
                  aria-hidden="true"
                  className="inline-block transition-transform duration-300 group-hover:translate-x-1"
                >
                  →
                </span>
              </a>

              <a
                href="#fundamentos"
                className="group inline-flex items-center justify-center gap-2 rounded-full border border-white/20 bg-black/45 px-6 py-3.5 text-sm font-normal tracking-[-0.01em] text-[#f5f0eb] backdrop-blur-md transition-all duration-300 hover:border-[#e6a38c]/60 hover:bg-black/60 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#e6a38c]"
              >
                <span>Fundamentos Matemáticos</span>
                <span
                  aria-hidden="true"
                  className="inline-block text-[#e6a38c] transition-transform duration-300 group-hover:translate-x-1"
                >
                  →
                </span>
              </a>
            </div>
          </div>

          {/* Discreet mathematical footer of Hero + scroll cue */}
          <div className="mt-14 flex flex-col items-start justify-between gap-6 border-t border-white/15 pt-6 sm:flex-row sm:items-center">
            <div className="inline-flex flex-wrap items-center gap-x-4 gap-y-2 rounded-xl border border-white/15 bg-black/45 px-4 py-2.5 font-mono text-xs tracking-[0.06em] text-[#f2ebe5] backdrop-blur-md sm:text-[13px]">
              <span>C(x, y, z) = a·xy + b·xz + d·yz</span>
              <span aria-hidden="true" className="text-white/30">
                |
              </span>
              <span>V = xyz</span>
              <span aria-hidden="true" className="text-white/30">
                |
              </span>
              <span>
                z<sub className="relative top-[0.2em] text-[0.72em]">mín</sub> ≤ z ≤ z
                <sub className="relative top-[0.2em] text-[0.72em]">máx</sub>
              </span>
            </div>

            <a
              href="#modelo"
              aria-label="Rolar para o modelo matemático"
              className="group inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-full border border-white/20 bg-black/45 text-[#f0e9e3] backdrop-blur-md transition-all duration-300 hover:border-[#e6a38c]/60 hover:bg-black/60 hover:text-white"
            >
              <svg
                width="16"
                height="16"
                viewBox="0 0 16 16"
                fill="none"
                aria-hidden="true"
                className="transition-transform duration-300 group-hover:translate-y-0.5"
              >
                <path
                  d="M8 3.25V12.75M8 12.75L4 8.75M8 12.75L12 8.75"
                  stroke="currentColor"
                  strokeWidth="1.25"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </a>
          </div>
        </section>

        {/* Section 1: Mathematical Model */}
        <section
          id="modelo"
          className="scroll-mt-20 border-t border-white/15 py-24 sm:py-28"
        >
          <div className="mx-auto max-w-6xl px-6 sm:px-8">
            <div className="max-w-2xl">
              <p className="font-mono text-[11px] uppercase tracking-[0.26em] text-[#f2d0c2] drop-shadow-[0_2px_12px_rgba(0,0,0,0.8)]">
                MODELO DE OTIMIZAÇÃO
              </p>
              <h2 className="mt-4 text-2xl font-light tracking-[-0.025em] text-white drop-shadow-[0_2px_18px_rgba(0,0,0,0.75)] sm:text-4xl">
                Menos desperdício de material. Dimensões exatas.
              </h2>
              <p className="mt-4 text-sm leading-relaxed text-[#ece5df] drop-shadow-[0_2px_14px_rgba(0,0,0,0.85)] sm:text-base">
                Formulação analítica para caixas fechadas de volume fixo,
                determinando proporções ótimas entre base e altura para reduzir
                o custo total de papelão.
              </p>
            </div>

            <div className="mt-14 grid gap-6 md:grid-cols-3">
              {modelCards.map((card) => (
                <article
                  key={card.index}
                  className="group relative rounded-2xl border border-white/15 bg-black/45 p-7 backdrop-blur-md transition-colors duration-300 hover:border-[#e6a38c]/45 hover:bg-black/55"
                >
                  <span className="font-mono text-xs tracking-[0.22em] text-[#e6a38c]">
                    {card.index}
                  </span>
                  <h3 className="mt-5 text-lg font-normal tracking-[-0.015em] text-white">
                    {card.title}
                  </h3>
                  <p className="mt-3 text-sm leading-relaxed text-[#dfd8d2]">
                    {card.description}
                  </p>
                </article>
              ))}
            </div>
          </div>
        </section>

        {/* Section 2: Optimality Criteria */}
        <section
          id="fundamentos"
          className="scroll-mt-20 border-t border-white/15 py-24 sm:py-28"
        >
          <div className="mx-auto max-w-6xl px-6 sm:px-8">
            <div className="flex flex-col justify-between gap-6 md:flex-row md:items-end">
              <div className="max-w-xl">
                <p className="font-mono text-[11px] uppercase tracking-[0.26em] text-[#f2d0c2] drop-shadow-[0_2px_12px_rgba(0,0,0,0.8)]">
                  FUNDAMENTOS ANALÍTICOS
                </p>
                <h2 className="mt-4 text-2xl font-light tracking-[-0.025em] text-white drop-shadow-[0_2px_18px_rgba(0,0,0,0.75)] sm:text-4xl">
                  Verificação rigorosa de mínimo global.
                </h2>
              </div>

              <a
                href="#inicio"
                className="group inline-flex items-center gap-2 self-start rounded-full border border-white/15 bg-black/45 px-4 py-2 font-mono text-xs uppercase tracking-[0.2em] text-[#ede6e0] backdrop-blur-md transition-all duration-300 hover:border-[#e6a38c]/50 hover:bg-black/60 hover:text-white md:self-auto"
              >
                <span>VOLTAR AO TOPO</span>
                <span
                  aria-hidden="true"
                  className="inline-block transition-transform duration-300 group-hover:-translate-y-0.5"
                >
                  ↑
                </span>
              </a>
            </div>

            <div className="mt-14 grid gap-6 md:grid-cols-3">
              {analyticalModules.map((moduleItem) => (
                <article
                  key={moduleItem.code}
                  className="flex flex-col justify-between rounded-2xl border border-white/15 bg-black/45 p-7 backdrop-blur-md transition-all duration-300 hover:border-[#e6a38c]/45 hover:bg-black/55"
                >
                  <div>
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-[11px] tracking-[0.22em] text-[#d9cfc8]">
                        {moduleItem.code}
                      </span>
                      <span className="h-1.5 w-1.5 rounded-full bg-[#e6a38c]" />
                    </div>
                    <h3 className="mt-6 text-lg font-normal tracking-[-0.015em] text-white">
                      {moduleItem.title}
                    </h3>
                    <p className="mt-3 text-sm leading-relaxed text-[#dfd8d2]">
                      {moduleItem.description}
                    </p>
                  </div>

                  <div className="mt-8 h-px w-full bg-gradient-to-r from-[#e6a38c]/50 via-white/15 to-transparent" />
                </article>
              ))}
            </div>
          </div>
        </section>

        {/* Section 3: Interactive Optimization Solver */}
        <section
          id="solver"
          className="scroll-mt-20 border-t border-white/15 py-24 sm:py-28"
        >
          <div className="mx-auto max-w-6xl px-6 sm:px-8">
            <div className="flex flex-col justify-between gap-6 md:flex-row md:items-end">
              <div className="max-w-2xl">
                <p className="font-mono text-[11px] uppercase tracking-[0.26em] text-[#f2d0c2] drop-shadow-[0_2px_12px_rgba(0,0,0,0.8)]">
                  SIMULAÇÃO EM TEMPO REAL
                </p>
                <h2 className="mt-4 text-2xl font-light tracking-[-0.025em] text-white drop-shadow-[0_2px_18px_rgba(0,0,0,0.75)] sm:text-4xl">
                  Solver de dimensionamento ótimo.
                </h2>
                <p className="mt-4 text-sm leading-relaxed text-[#ece5df] drop-shadow-[0_2px_14px_rgba(0,0,0,0.85)] sm:text-base">
                  Monte o pedido a partir do catálogo de 250 SKUs, ajuste folga,
                  limites de altura e papelão ondulado para calcular a embalagem
                  ótima e sua prova matemática completa via FastAPI + SciPy.
                </p>
              </div>
            </div>

            <OptimizationSolver />
          </div>
        </section>
      </main>

      {/* Translucent Footer floating over interactive background */}
      <footer className="relative z-10 border-t border-white/15 bg-black/45 backdrop-blur-md py-8">
        <div className="mx-auto flex max-w-6xl flex-col items-center justify-between gap-4 px-6 text-xs text-[#dfd8d2] sm:flex-row sm:px-8">
          <span className="font-mono uppercase tracking-[0.26em] text-[#f4f0eb]">
            OPTIMIZATION
          </span>
          <span>Otimização é liberdade</span>
        </div>
      </footer>
    </div>
  );
}
