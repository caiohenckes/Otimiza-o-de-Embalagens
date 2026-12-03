"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { MathProofPanel } from "./MathProofPanel";

const API_BASE = "http://127.0.0.1:8000";

type ProdutoCatalogo = {
  id: string;
  nome: string;
  categoria: string;
  comprimento_cm: number;
  largura_cm: number;
  altura_cm: number;
  volume_l: number;
  fragil_ou_pesado: boolean;
  exige_em_pe: boolean;
};

type ItemPedido = {
  id: string;
  qty: number;
};

type PerfilPapelao = {
  id: string;
  nome: string;
  rotulo_curto: string;
  preco_m2: number;
  fator_aba_tampa: number;
  descricao_tecnica: string;
};

type CatalogoResponse = {
  total: number;
  categorias: string[];
  produtos: ProdutoCatalogo[];
  presets: Record<string, ItemPedido[]>;
  selecao_inicial: ItemPedido[];
  perfis_papelao: PerfilPapelao[];
};

type CurvaPontoX = { x_cm: number; custo: number };
type CurvaPontoZ = { z_cm: number; custo: number };

type DecomposicaoFace = {
  nome: string;
  custo: number;
  pct: number;
  custo_m2: number;
};

type CenarioComparativo = {
  nome: string;
  regime: string;
  x_cm: number;
  y_cm: number;
  z_cm: number;
  area_geom_m2: number;
  area_material_m2: number;
  custo_unit: number;
  custo_lote: number;
  variacao_pct: number;
};

type ComparacaoSlsqpLinha = {
  metrica: string;
  analitico: number;
  numerico: number;
  erro: number;
};

type OtimizacaoResponse = {
  pedido: {
    total_unidades: number;
    volume_base_l: number;
    volume_exigido_l: number;
    fator_folga: number;
    z_min_cm: number;
    z_max_cm: number | null;
    item_mais_alto: string | null;
    maior_dimensao_horizontal_cm: number;
    contem_fragil_ou_pesado: boolean;
    contem_construcao: boolean;
    exige_reforco_estrutural: boolean;
    perfil_custo_recomendado: string;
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
    custo_comum: number;
    economia_unit: number;
    economia_pct: number;
    batch: number;
    custo_lote: number;
    economia_lote: number;
    area_geom_m2: number;
    area_material_m2: number;
    regime_curto: string;
    regime_formal: string;
    regime_explicacao: string;
    restricao_ativa: string;
  };
  curvas: {
    cx: CurvaPontoX[];
    cz: CurvaPontoZ[];
  };
  decomposicao_faces: DecomposicaoFace[];
  cenarios: CenarioComparativo[];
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
    latex_objetivo: string;
    latex_kkt: string;
    latex_gradientes: string;
    latex_hessiana_reduzida: string;
    latex_hessianas_orladas: string;
    slsqp: {
      sucesso: boolean;
      mensagem: string;
      comparacao: ComparacaoSlsqpLinha[];
    };
  };
};

type HeightMode = "auto" | "shelf" | "fixed";
type ResultTab = "resumo" | "sensibilidade";

function fmtNum(value: number | null | undefined, decimals = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return new Intl.NumberFormat("pt-BR", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(value);
}

function fmtBRL(value: number | null | undefined, decimals = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return new Intl.NumberFormat("pt-BR", {
    style: "currency",
    currency: "BRL",
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(value);
}

function IsometricBoxSvg({
  xCm,
  yCm,
  zCm,
}: {
  xCm: number;
  yCm: number;
  zCm: number;
}) {
  const maxDim = Math.max(xCm, yCm, zCm, 1);
  const scale = 96 / maxDim;
  const L = xCm * scale;
  const W = yCm * scale;
  const H = zCm * scale;
  const cos30 = Math.cos(Math.PI / 6);
  const sin30 = Math.sin(Math.PI / 6);

  const proj = (x: number, y: number, z: number): [number, number] => [
    260 + (x - y) * cos30,
    162 + (x + y) * sin30 - z,
  ];
  const pts = (arr: [number, number][]) =>
    arr.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");

  const p000 = proj(0, 0, 0);
  const pL00 = proj(L, 0, 0);
  const p0W0 = proj(0, W, 0);
  const pLW0 = proj(L, W, 0);
  const p00H = proj(0, 0, H);
  const pL0H = proj(L, 0, H);
  const p0WH = proj(0, W, H);
  const pLWH = proj(L, W, H);

  const tw = Math.min(W * 0.15, 11);
  const t1 = proj(0, W / 2 - tw, H);
  const t2 = proj(L, W / 2 - tw, H);
  const t3 = proj(L, W / 2 + tw, H);
  const t4 = proj(0, W / 2 + tw, H);

  const off = 16;
  const cx1 = proj(0, W + off, 0);
  const cx2 = proj(L, W + off, 0);
  const cy1 = proj(L + off, 0, 0);
  const cy2 = proj(L + off, W, 0);
  const cz1 = proj(0, W + off, 0);
  const cz2 = proj(0, W + off, H);

  void p000;

  return (
    <svg
      viewBox="0 0 520 265"
      className="h-auto w-full max-w-[490px]"
      role="img"
      aria-label={`Projeção isométrica da caixa ótima ${fmtNum(xCm, 1)} por ${fmtNum(yCm, 1)} por ${fmtNum(zCm, 1)} cm`}
    >
      <polygon
        points={pts([p0W0, pLW0, pLWH, p0WH])}
        fill="rgba(244, 240, 235, 0.10)"
        stroke="rgba(244, 240, 235, 0.72)"
        strokeWidth="1.25"
      />
      <polygon
        points={pts([pLW0, pL00, pL0H, pLWH])}
        fill="rgba(244, 240, 235, 0.05)"
        stroke="rgba(244, 240, 235, 0.72)"
        strokeWidth="1.25"
      />
      <polygon
        points={pts([p00H, pL0H, pLWH, p0WH])}
        fill="rgba(244, 240, 235, 0.16)"
        stroke="rgba(244, 240, 235, 0.88)"
        strokeWidth="1.3"
      />
      <polygon
        points={pts([t1, t2, t3, t4])}
        fill="rgba(230, 163, 140, 0.85)"
        stroke="rgba(244, 240, 235, 0.9)"
        strokeWidth="1"
      />

      <line
        x1={cx1[0]}
        y1={cx1[1]}
        x2={cx2[0]}
        y2={cx2[1]}
        stroke="rgba(244, 240, 235, 0.6)"
        strokeWidth="1.1"
        strokeDasharray="3 3"
      />
      <text
        x={(cx1[0] + cx2[0]) / 2}
        y={(cx1[1] + cx2[1]) / 2 + 16}
        textAnchor="middle"
        fill="#f4f0eb"
        fontFamily="var(--font-geist-mono), monospace"
        fontSize="11"
      >
        x = {fmtNum(xCm, 1)} cm
      </text>

      <line
        x1={cy1[0]}
        y1={cy1[1]}
        x2={cy2[0]}
        y2={cy2[1]}
        stroke="rgba(244, 240, 235, 0.6)"
        strokeWidth="1.1"
        strokeDasharray="3 3"
      />
      <text
        x={(cy1[0] + cy2[0]) / 2 + 8}
        y={(cy1[1] + cy2[1]) / 2 + 15}
        textAnchor="start"
        fill="#f4f0eb"
        fontFamily="var(--font-geist-mono), monospace"
        fontSize="11"
      >
        y = {fmtNum(yCm, 1)} cm
      </text>

      <line
        x1={cz1[0]}
        y1={cz1[1]}
        x2={cz2[0]}
        y2={cz2[1]}
        stroke="#e6a38c"
        strokeWidth="1.35"
      />
      <text
        x={cz1[0] - 10}
        y={(cz1[1] + cz2[1]) / 2 + 3}
        textAnchor="end"
        fill="#f2d0c2"
        fontFamily="var(--font-geist-mono), monospace"
        fontSize="11"
      >
        z = {fmtNum(zCm, 1)} cm
      </text>
    </svg>
  );
}

function GlassLineChart({
  title,
  points,
  xOpt,
  yOpt,
  optLabel,
}: {
  title: string;
  points: { x: number; y: number }[];
  xOpt: number;
  yOpt: number;
  optLabel: string;
}) {
  if (!points.length) return null;

  const W = 520;
  const H = 185;
  const padL = 62;
  const padR = 16;
  const padT = 18;
  const padB = 28;

  let xMin = Infinity;
  let xMax = -Infinity;
  let yMin = Infinity;
  let yMax = -Infinity;

  for (const pt of points) {
    if (pt.x < xMin) xMin = pt.x;
    if (pt.x > xMax) xMax = pt.x;
    if (pt.y < yMin) yMin = pt.y;
    if (pt.y > yMax) yMax = pt.y;
  }
  if (yOpt < yMin) yMin = yOpt;
  if (yOpt > yMax) yMax = yOpt;

  const y0 = yMin * 0.94;
  const y1 = yMax * 1.04;
  const xSpan = Math.max(1e-6, xMax - xMin);
  const ySpan = Math.max(1e-6, y1 - y0);

  const mx = (v: number) => padL + ((v - xMin) / xSpan) * (W - padL - padR);
  const my = (v: number) => padT + (H - padT - padB) - ((v - y0) / ySpan) * (H - padT - padB);

  const polyline = points.map((p) => `${mx(p.x).toFixed(1)},${my(p.y).toFixed(1)}`).join(" ");
  const ox = mx(xOpt);
  const oy = my(yOpt);
  const alignRight = ox > W - 125;

  return (
    <div className="rounded-xl border border-white/10 bg-black/40 p-4">
      <p className="mb-2 font-mono text-[10px] uppercase tracking-[0.18em] text-[#f2d0c2]">
        {title}
      </p>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="h-auto w-full"
        role="img"
        aria-label={title}
      >
        <line
          x1={padL}
          y1={padT}
          x2={padL}
          y2={H - padB}
          stroke="rgba(255,255,255,0.28)"
          strokeWidth="1"
        />
        <line
          x1={padL}
          y1={H - padB}
          x2={W - padR}
          y2={H - padB}
          stroke="rgba(255,255,255,0.28)"
          strokeWidth="1"
        />
        <line
          x1={ox}
          y1={padT}
          x2={ox}
          y2={H - padB}
          stroke="#e6a38c"
          strokeWidth="1.2"
          strokeDasharray="3 3"
        />
        <polyline
          points={polyline}
          fill="none"
          stroke="#f4f0eb"
          strokeWidth="1.9"
        />
        <circle
          cx={ox}
          cy={oy}
          r="4.5"
          fill="#e6a38c"
          stroke="#0c0a0d"
          strokeWidth="1.4"
        />
        <text
          x={alignRight ? ox - 10 : ox + 10}
          y={Math.max(padT + 12, oy - 9)}
          textAnchor={alignRight ? "end" : "start"}
          fill="#f2d0c2"
          fontFamily="var(--font-geist-mono), monospace"
          fontSize="10.5"
        >
          {optLabel}
        </text>
        <text
          x={padL - 7}
          y={padT + 6}
          textAnchor="end"
          fill="#c7beb7"
          fontFamily="var(--font-geist-mono), monospace"
          fontSize="9.5"
        >
          {fmtBRL(y1)}
        </text>
        <text
          x={padL - 7}
          y={H - padB}
          textAnchor="end"
          fill="#c7beb7"
          fontFamily="var(--font-geist-mono), monospace"
          fontSize="9.5"
        >
          {fmtBRL(y0)}
        </text>
        <text
          x={padL}
          y={H - 8}
          textAnchor="start"
          fill="#c7beb7"
          fontFamily="var(--font-geist-mono), monospace"
          fontSize="9.5"
        >
          {fmtNum(xMin, 0)} cm
        </text>
        <text
          x={W - padR}
          y={H - 8}
          textAnchor="end"
          fill="#c7beb7"
          fontFamily="var(--font-geist-mono), monospace"
          fontSize="9.5"
        >
          {fmtNum(xMax, 0)} cm
        </text>
      </svg>
    </div>
  );
}

export function OptimizationSolver() {
  // Estado do catálogo vindo da API
  const [catalogo, setCatalogo] = useState<CatalogoResponse | null>(null);
  const [catalogoCarregando, setCatalogoCarregando] = useState(true);

  // Filtros do catálogo de 250 SKUs
  const [busca, setBusca] = useState("");
  const [categoriaFiltro, setCategoriaFiltro] = useState("");
  const [skuSelecionado, setSkuSelecionado] = useState("");
  const [qtdAdicionar, setQtdAdicionar] = useState(1);

  // Estado do pedido e restrições enviadas para POST /api/otimizar
  const [order, setOrder] = useState<ItemPedido[]>([]);
  const [presetAtivo, setPresetAtivo] = useState<string>("");
  const [slack, setSlack] = useState(1.2);
  const [heightMode, setHeightMode] = useState<HeightMode>("auto");
  const [shelfMaxCm, setShelfMaxCm] = useState(25);
  const [fixedHeightCm, setFixedHeightCm] = useState(20);
  const [applyZmin, setApplyZmin] = useState(true);
  const [cardboardPrice, setCardboardPrice] = useState(11.8);
  const [batch, setBatch] = useState<1000 | 10000>(1000);

  // Estado da resposta da API e controle de abas
  const [resultTab, setResultTab] = useState<ResultTab>("resumo");
  const [isOptimizing, setIsOptimizing] = useState(false);
  const [apiOffline, setApiOffline] = useState(false);
  const [infeasibleError, setInfeasibleError] = useState<string | null>(null);
  const [generalError, setGeneralError] = useState<string | null>(null);
  const [data, setData] = useState<OtimizacaoResponse | null>(null);

  const requestSeqRef = useRef(0);

  const catalogById = useMemo(() => {
    const map: Record<string, ProdutoCatalogo> = {};
    if (catalogo) {
      for (const p of catalogo.produtos) {
        map[p.id] = p;
      }
    }
    return map;
  }, [catalogo]);

  const produtosFiltrados = useMemo(() => {
    if (!catalogo) return [];
    const q = busca.trim().toLowerCase();
    return catalogo.produtos.filter((p) => {
      const okCat = !categoriaFiltro || p.categoria === categoriaFiltro;
      const okQ =
        !q ||
        p.nome.toLowerCase().includes(q) ||
        p.id.toLowerCase().includes(q) ||
        p.categoria.toLowerCase().includes(q);
      return okCat && okQ;
    });
  }, [catalogo, busca, categoriaFiltro]);

  const skuEfetivo = useMemo(() => {
    if (!produtosFiltrados.length) return "";
    if (produtosFiltrados.some((p) => p.id === skuSelecionado)) {
      return skuSelecionado;
    }
    return produtosFiltrados[0].id;
  }, [produtosFiltrados, skuSelecionado]);

  const aplicarCatalogo = useCallback((json: CatalogoResponse) => {
    setCatalogo(json);
    setOrder(json.selecao_inicial.map((it) => ({ ...it })));
    const primeiroPreset = Object.keys(json.presets)[0] ?? "";
    setPresetAtivo(primeiroPreset);
    if (json.produtos.length > 0) {
      setSkuSelecionado(json.produtos[0].id);
    }

    const byId: Record<string, ProdutoCatalogo> = {};
    for (const p of json.produtos) byId[p.id] = p;
    const temPesado = json.selecao_inicial.some((it) => {
      const p = byId[it.id];
      return (
        p &&
        (p.fragil_ou_pesado ||
          p.categoria === "Material de Construção e Ferramentas")
      );
    });
    setCardboardPrice(temPesado ? 11.8 : 6.5);
  }, []);

  const handleReconectar = useCallback(async () => {
    setCatalogoCarregando(true);
    setApiOffline(false);
    setGeneralError(null);
    try {
      const resp = await fetch(`${API_BASE}/api/catalogo`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const json: CatalogoResponse = await resp.json();
      aplicarCatalogo(json);
    } catch {
      setApiOffline(true);
      setGeneralError(
        "Backend FastAPI indisponível em http://127.0.0.1:8000. Inicie o servidor com: .venv/bin/uvicorn api_servidor:app --host 127.0.0.1 --port 8000",
      );
    } finally {
      setCatalogoCarregando(false);
    }
  }, [aplicarCatalogo]);

  useEffect(() => {
    let cancelled = false;
    fetch(`${API_BASE}/api/catalogo`)
      .then(async (resp) => {
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        return (await resp.json()) as CatalogoResponse;
      })
      .then((json) => {
        if (cancelled) return;
        setApiOffline(false);
        setGeneralError(null);
        aplicarCatalogo(json);
      })
      .catch(() => {
        if (cancelled) return;
        setApiOffline(true);
        setGeneralError(
          "Backend FastAPI indisponível em http://127.0.0.1:8000. Inicie o servidor com: .venv/bin/uvicorn api_servidor:app --host 127.0.0.1 --port 8000",
        );
      })
      .finally(() => {
        if (!cancelled) setCatalogoCarregando(false);
      });
    return () => {
      cancelled = true;
    };
  }, [aplicarCatalogo]);

  const pedidoVazio = Boolean(catalogo && order.length === 0);

  // Chamada automática para POST /api/otimizar sempre que pedido ou restrições mudarem
  useEffect(() => {
    if (!catalogo || order.length === 0) return;

    const seq = ++requestSeqRef.current;
    const timer = window.setTimeout(async () => {
      setIsOptimizing(true);
      setInfeasibleError(null);
      setGeneralError(null);
      setApiOffline(false);

      try {
        const resp = await fetch(`${API_BASE}/api/otimizar`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            items: order,
            slack,
            height_mode: heightMode,
            shelf_max_cm: shelfMaxCm,
            fixed_height_cm: fixedHeightCm,
            apply_zmin: applyZmin,
            cardboard_price: cardboardPrice,
            batch,
          }),
        });

        if (seq !== requestSeqRef.current) return;

        let payload: unknown = null;
        try {
          payload = await resp.json();
        } catch {
          payload = null;
        }

        if (!resp.ok) {
          const detail =
            payload &&
            typeof payload === "object" &&
            "detail" in payload &&
            typeof (payload as { detail?: unknown }).detail === "string"
              ? (payload as { detail: string }).detail
              : `Erro HTTP ${resp.status} ao otimizar embalagem.`;

          if (resp.status === 422) {
            setInfeasibleError(detail);
          } else {
            setGeneralError(detail);
          }
          return;
        }

        setData(payload as OtimizacaoResponse);
      } catch {
        if (seq !== requestSeqRef.current) return;
        setApiOffline(true);
        setGeneralError(
          "Não foi possível conectar ao backend FastAPI em http://127.0.0.1:8000/api/otimizar. Verifique se o servidor está ativo.",
        );
      } finally {
        if (seq === requestSeqRef.current) {
          setIsOptimizing(false);
        }
      }
    }, 120);

    return () => window.clearTimeout(timer);
  }, [
    catalogo,
    order,
    slack,
    heightMode,
    shelfMaxCm,
    fixedHeightCm,
    applyZmin,
    cardboardPrice,
    batch,
  ]);

  const handleAplicarPreset = (nomePreset: string) => {
    if (!catalogo || !catalogo.presets[nomePreset]) return;
    const itensPreset = catalogo.presets[nomePreset].map((it) => ({ ...it }));
    setOrder(itensPreset);
    setPresetAtivo(nomePreset);
    const temPesado = itensPreset.some((it) => {
      const p = catalogById[it.id];
      return (
        p &&
        (p.fragil_ou_pesado ||
          p.categoria === "Material de Construção e Ferramentas")
      );
    });
    setCardboardPrice(temPesado ? 11.8 : 6.5);
  };

  const handleAdicionarItem = () => {
    if (!skuEfetivo) return;
    const qtd = Math.max(1, Math.min(100, Math.floor(qtdAdicionar) || 1));
    setOrder((prev) => {
      const exists = prev.find((it) => it.id === skuEfetivo);
      if (exists) {
        return prev.map((it) =>
          it.id === skuEfetivo
            ? { ...it, qty: Math.min(100, it.qty + qtd) }
            : it,
        );
      }
      return [...prev, { id: skuEfetivo, qty: qtd }];
    });
    setPresetAtivo("Personalizado");
  };

  const handleAlterarQuantidade = (skuId: string, novaQtd: number) => {
    setOrder((prev) => {
      if (novaQtd <= 0) {
        return prev.filter((it) => it.id !== skuId);
      }
      return prev.map((it) =>
        it.id === skuId ? { ...it, qty: Math.min(100, Math.floor(novaQtd)) } : it,
      );
    });
    setPresetAtivo("Personalizado");
  };

  const handleRemoverItem = (skuId: string) => {
    setOrder((prev) => prev.filter((it) => it.id !== skuId));
    setPresetAtivo("Personalizado");
  };

  const handleAjustarPrateleiraParaZmin = () => {
    let maiorAltura = 25;
    for (const it of order) {
      const prod = catalogById[it.id];
      if (prod && prod.altura_cm > maiorAltura) {
        maiorAltura = Math.ceil(prod.altura_cm);
      }
    }
    setShelfMaxCm(maiorAltura);
  };

  const totalUnidadesPedido = useMemo(
    () => order.reduce((acc, it) => acc + it.qty, 0),
    [order],
  );

  const pedidoTemPesadoOuFragil = useMemo(
    () =>
      order.some((it) => {
        const p = catalogById[it.id];
        return (
          p &&
          (p.fragil_ou_pesado ||
            p.categoria === "Material de Construção e Ferramentas")
        );
      }),
    [order, catalogById],
  );

  const activeData = pedidoVazio ? null : data;
  const activeInfeasibleError = pedidoVazio ? null : infeasibleError;
  const activeGeneralError = pedidoVazio
    ? "Pedido vazio. Selecione um preset ou adicione ao menos um SKU do catálogo para executar a otimização."
    : generalError;

  return (
    <div className="mt-12 flex flex-col gap-6">
      {/* Barra de status da API + Lote */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-white/15 bg-black/50 px-5 py-3.5 backdrop-blur-md">
        <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] uppercase tracking-[0.16em]">
          <span className="inline-flex items-center gap-2 text-[#f4f0eb]">
            <span
              className={`h-2 w-2 rounded-full ${
                apiOffline
                  ? "bg-[#e67e73]"
                  : infeasibleError
                    ? "bg-[#e6a38c]"
                    : isOptimizing || catalogoCarregando
                      ? "bg-[#f2d0c2]"
                      : "bg-[#6fd0b8]"
              }`}
            />
            {apiOffline
              ? "API OFFLINE (127.0.0.1:8000)"
              : infeasibleError
                ? "RESTRIÇÃO INVIÁVEL (HTTP 422)"
                : isOptimizing
                  ? "CALCULANDO VIA FASTAPI + SCIPY"
                  : catalogo
                    ? `FASTAPI CONECTADO · ${catalogo.total} SKUS`
                    : "CONECTANDO..."}
          </span>
          <span className="hidden text-white/25 sm:inline">|</span>
          <span className="text-[#cfc7c0]">
            PEDIDO: {order.length} SKUS · {totalUnidadesPedido} UN
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="inline-flex rounded-full border border-white/15 bg-black/45 p-0.5 font-mono text-[11px]">
            {([1000, 10000] as const).map((loteOp) => (
              <button
                key={loteOp}
                type="button"
                onClick={() => setBatch(loteOp)}
                className={`rounded-full px-3 py-1 uppercase tracking-[0.12em] transition-colors ${
                  batch === loteOp
                    ? "bg-[#f4ece6] font-medium text-[#0c0a0d]"
                    : "text-[#d9cfc8] hover:text-white"
                }`}
              >
                Lote {loteOp.toLocaleString("pt-BR")}
              </button>
            ))}
          </div>

          {apiOffline && (
            <button
              type="button"
              onClick={() => void handleReconectar()}
              className="rounded-full border border-[#e6a38c]/60 bg-black/60 px-3.5 py-1.5 font-mono text-[11px] uppercase tracking-[0.14em] text-[#f2d0c2] transition-colors hover:border-[#e6a38c] hover:text-white"
            >
              Reconectar
            </button>
          )}
        </div>
      </div>

      {/* Alertas claros para API offline ou restrição inviável (422) */}
      {(activeGeneralError || activeInfeasibleError) && (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-[#e67e73]/50 bg-[#2a1212]/75 px-6 py-4 text-sm text-[#f7d5d2] backdrop-blur-md"
        >
          <div className="max-w-3xl">
            <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-[#f0a59d]">
              {apiOffline
                ? "Falha de comunicação com o backend FastAPI"
                : activeInfeasibleError
                  ? "Restrição de altura inviável (HTTP 422)"
                  : "Atenção"}
            </p>
            <p className="mt-1 leading-relaxed">
              {activeInfeasibleError ?? activeGeneralError}
            </p>
          </div>
          {activeInfeasibleError && heightMode === "shelf" && (
            <button
              type="button"
              onClick={handleAjustarPrateleiraParaZmin}
              className="shrink-0 rounded-full bg-[#f4ece6] px-4 py-2 font-mono text-[11px] font-medium uppercase tracking-[0.14em] text-[#0c0a0d] transition-colors hover:bg-white"
            >
              Ajustar prateleira para z_mín
            </button>
          )}
        </div>
      )}

      {/* Grid principal: Esquerda (Catálogo 250 + Parâmetros) | Direita (Resultados + Abas) */}
      <div className="grid gap-6 lg:grid-cols-12 items-start">
        {/* COLUNA ESQUERDA: PEDIDO & RESTRIÇÕES */}
        <div className="flex flex-col gap-5 lg:col-span-5">
          {/* Card 1: Catálogo de 250 SKUs + Presets + Carrinho Editável */}
          <div className="rounded-2xl border border-white/15 bg-black/45 p-6 backdrop-blur-md">
            <div className="flex items-center justify-between border-b border-white/10 pb-3.5">
              <span className="font-mono text-[11px] uppercase tracking-[0.22em] text-[#f2d0c2]">
                01 · CATÁLOGO (250 SKUS) E PEDIDO
              </span>
              <button
                type="button"
                onClick={() => {
                  setOrder([]);
                  setPresetAtivo("Personalizado");
                }}
                className="font-mono text-[10px] uppercase tracking-[0.16em] text-[#d9cfc8] transition-colors hover:text-[#f0a59d]"
              >
                Limpar pedido
              </button>
            </div>

            {/* Presets de Pedidos Realistas */}
            {catalogo && (
              <div className="mt-4">
                <p className="font-mono text-[10px] uppercase tracking-[0.18em] text-[#c7beb7]">
                  Presets rápidos de pedido
                </p>
                <div className="mt-2 flex flex-wrap gap-2">
                  {Object.keys(catalogo.presets).map((nomePreset) => (
                    <button
                      key={nomePreset}
                      type="button"
                      onClick={() => handleAplicarPreset(nomePreset)}
                      className={`rounded-full border px-3 py-1 font-mono text-[10px] uppercase tracking-[0.1em] transition-colors ${
                        presetAtivo === nomePreset
                          ? "border-[#e6a38c] bg-[#e6a38c]/20 text-white"
                          : "border-white/15 bg-black/40 text-[#dfd8d2] hover:border-white/35 hover:text-white"
                      }`}
                    >
                      {nomePreset}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Busca e Filtro por Categoria */}
            <div className="mt-5 grid gap-3 sm:grid-cols-2">
              <div>
                <label
                  htmlFor="catalog-search"
                  className="block font-mono text-[10px] uppercase tracking-[0.16em] text-[#c7beb7]"
                >
                  Buscar SKU ou nome
                </label>
                <input
                  id="catalog-search"
                  type="search"
                  value={busca}
                  onChange={(e) => setBusca(e.target.value)}
                  placeholder="Ex.: garrafa, tinta, resma"
                  className="mt-1.5 w-full rounded-xl border border-white/15 bg-black/55 px-3.5 py-2 font-mono text-xs text-white placeholder:text-white/35 focus:border-[#e6a38c] focus:outline-none"
                />
              </div>
              <div>
                <label
                  htmlFor="catalog-category"
                  className="block font-mono text-[10px] uppercase tracking-[0.16em] text-[#c7beb7]"
                >
                  Categoria
                </label>
                <select
                  id="catalog-category"
                  value={categoriaFiltro}
                  onChange={(e) => setCategoriaFiltro(e.target.value)}
                  className="mt-1.5 w-full rounded-xl border border-white/15 bg-[#121014] px-3 py-2 font-mono text-xs text-white focus:border-[#e6a38c] focus:outline-none"
                >
                  <option value="">
                    Todas ({catalogo?.total ?? 250})
                  </option>
                  {(catalogo?.categorias ?? []).map((cat) => (
                    <option key={cat} value={cat}>
                      {cat}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {/* Seletor em largura total + Quantidade + Adicionar */}
            <div className="mt-3.5">
              <div className="flex items-center justify-between font-mono text-[10px] uppercase tracking-[0.14em] text-[#c7beb7]">
                <label htmlFor="catalog-select">Produto ({produtosFiltrados.length} disponíveis)</label>
              </div>
              <select
                id="catalog-select"
                value={skuEfetivo}
                onChange={(e) => setSkuSelecionado(e.target.value)}
                disabled={!produtosFiltrados.length}
                className="mt-1.5 w-full rounded-xl border border-white/15 bg-[#121014] px-3.5 py-2.5 font-mono text-xs text-white focus:border-[#e6a38c] focus:outline-none disabled:opacity-50"
              >
                {produtosFiltrados.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.nome} — {fmtNum(p.comprimento_cm, 1)}×{fmtNum(p.largura_cm, 1)}×
                    {fmtNum(p.altura_cm, 1)} cm ({fmtNum(p.volume_l, 2)} L) [{p.id}]
                  </option>
                ))}
              </select>

              <div className="mt-2.5 flex items-end gap-2.5">
                <div className="w-24 shrink-0">
                  <label
                    htmlFor="catalog-qty"
                    className="block font-mono text-[10px] uppercase tracking-[0.14em] text-[#c7beb7]"
                  >
                    Qtd
                  </label>
                  <input
                    id="catalog-qty"
                    type="number"
                    min={1}
                    max={100}
                    value={qtdAdicionar}
                    onChange={(e) =>
                      setQtdAdicionar(Math.max(1, Math.min(100, Number(e.target.value) || 1)))
                    }
                    className="mt-1 w-full rounded-xl border border-white/15 bg-black/55 px-3 py-2 text-center font-mono text-xs text-white focus:border-[#e6a38c] focus:outline-none"
                  />
                </div>
                <button
                  type="button"
                  onClick={handleAdicionarItem}
                  disabled={!skuEfetivo}
                  className="flex-1 rounded-full bg-[#f4ece6] px-4 py-2.5 font-mono text-xs font-medium uppercase tracking-[0.12em] text-[#0c0a0d] transition-colors hover:bg-white disabled:opacity-50"
                >
                  Adicionar item
                </button>
              </div>
            </div>

            {/* Lista editável de itens do pedido */}
            <div className="mt-5 border-t border-white/10 pt-4">
              <div className="mb-2.5 flex items-center justify-between font-mono text-[10px] uppercase tracking-[0.16em] text-[#c7beb7]">
                <span>Itens no pedido ({order.length})</span>
                <span>{totalUnidadesPedido} unidades</span>
              </div>
              {order.length === 0 ? (
                <p className="rounded-xl border border-dashed border-white/15 bg-black/30 px-4 py-4 text-center font-mono text-xs text-[#bdb4ad]">
                  Nenhum SKU selecionado.
                </p>
              ) : (
                <div className="max-h-60 space-y-2 overflow-y-auto pr-1">
                  {order.map((item) => {
                    const prod = catalogById[item.id];
                    if (!prod) return null;
                    return (
                      <div
                        key={item.id}
                        className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-white/10 bg-black/40 px-3.5 py-2.5"
                      >
                        <div className="min-w-0 flex-1">
                          <p className="truncate text-xs font-medium text-white">
                            {prod.nome}
                          </p>
                          <p className="mt-0.5 font-mono text-[10px] text-[#bdb4ad]">
                            {prod.id} · {fmtNum(prod.comprimento_cm, 1)}×
                            {fmtNum(prod.largura_cm, 1)}×{fmtNum(prod.altura_cm, 1)} cm ·{" "}
                            {fmtNum(prod.volume_l * item.qty, 2)} L
                            {prod.fragil_ou_pesado ? " · FRÁGIL/PESADO" : ""}
                            {prod.exige_em_pe ? " · EM PÉ" : ""}
                          </p>
                        </div>
                        <div className="flex items-center gap-1.5 shrink-0">
                          <button
                            type="button"
                            aria-label={`Diminuir quantidade de ${prod.nome}`}
                            onClick={() => handleAlterarQuantidade(item.id, item.qty - 1)}
                            className="h-7 w-7 rounded-lg border border-white/15 bg-black/50 font-mono text-xs text-white transition-colors hover:border-[#e6a38c]"
                          >
                            -
                          </button>
                          <input
                            type="number"
                            aria-label={`Quantidade de ${prod.nome}`}
                            min={1}
                            max={100}
                            value={item.qty}
                            onChange={(e) =>
                              handleAlterarQuantidade(item.id, Number(e.target.value) || 0)
                            }
                            className="h-7 w-11 rounded-lg border border-white/15 bg-black/60 text-center font-mono text-xs text-white focus:border-[#e6a38c] focus:outline-none"
                          />
                          <button
                            type="button"
                            aria-label={`Aumentar quantidade de ${prod.nome}`}
                            onClick={() => handleAlterarQuantidade(item.id, item.qty + 1)}
                            className="h-7 w-7 rounded-lg border border-white/15 bg-black/50 font-mono text-xs text-white transition-colors hover:border-[#e6a38c]"
                          >
                            +
                          </button>
                          <button
                            type="button"
                            onClick={() => handleRemoverItem(item.id)}
                            className="ml-1 rounded-lg border border-[#e67e73]/35 bg-[#2a1212]/60 px-2 py-1 font-mono text-[10px] uppercase text-[#f0a59d] transition-colors hover:border-[#e67e73] hover:text-white"
                          >
                            Remover
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </div>

          {/* Card 2: Folga, Restrição de Altura e Perfil de Papelão */}
          <div className="rounded-2xl border border-white/15 bg-black/45 p-6 backdrop-blur-md">
            <div className="border-b border-white/10 pb-3.5">
              <span className="font-mono text-[11px] uppercase tracking-[0.22em] text-[#f2d0c2]">
                02 · FOLGA, ALTURA E PAPELÃO
              </span>
            </div>

            {/* Fator de Folga */}
            <div className="mt-4">
              <div className="flex items-center justify-between font-mono text-xs">
                <label htmlFor="solver-slack" className="uppercase tracking-[0.14em] text-[#e5ded8]">
                  Fator de folga interna
                </label>
                <span className="rounded-full border border-[#e6a38c]/40 bg-[#e6a38c]/15 px-2.5 py-0.5 text-[11px] text-[#f2d0c2]">
                  {slack.toFixed(2)}x
                </span>
              </div>
              <input
                id="solver-slack"
                type="range"
                min={1.0}
                max={2.0}
                step={0.05}
                value={slack}
                onChange={(e) => setSlack(parseFloat(e.target.value))}
                className="mt-2.5 w-full accent-[#e6a38c]"
              />
              <div className="mt-1 flex justify-between font-mono text-[10px] text-[#bdb4ad]">
                <span>1,00x justo</span>
                <span>1,20x padrão</span>
                <span>2,00x proteção</span>
              </div>
            </div>

            {/* Modo de Altura */}
            <div className="mt-5 border-t border-white/10 pt-4">
              <p className="font-mono text-[10px] uppercase tracking-[0.18em] text-[#c7beb7]">
                Restrição de altura (z)
              </p>
              <div className="mt-2 grid grid-cols-3 gap-2">
                {(
                  [
                    { id: "auto", label: "Automática" },
                    { id: "shelf", label: "Prateleira" },
                    { id: "fixed", label: "Altura fixa" },
                  ] as const
                ).map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setHeightMode(m.id)}
                    className={`rounded-xl border px-2.5 py-2 font-mono text-[11px] uppercase tracking-[0.08em] transition-colors ${
                      heightMode === m.id
                        ? "border-[#e6a38c] bg-[#e6a38c]/20 text-white"
                        : "border-white/15 bg-black/40 text-[#d9cfc8] hover:border-white/30 hover:text-white"
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>

              {heightMode === "shelf" && (
                <div className="mt-3 space-y-2.5 rounded-xl border border-white/10 bg-black/35 p-3.5">
                  <div className="flex items-center justify-between gap-3">
                    <label
                      htmlFor="solver-shelf-max"
                      className="font-mono text-[11px] uppercase tracking-[0.12em] text-[#e5ded8]"
                    >
                      Altura máxima z_máx (cm)
                    </label>
                    <input
                      id="solver-shelf-max"
                      type="number"
                      min={10}
                      max={150}
                      step={0.5}
                      value={shelfMaxCm}
                      onChange={(e) =>
                        setShelfMaxCm(Math.max(5, Number(e.target.value) || 25))
                      }
                      className="w-24 rounded-lg border border-white/15 bg-black/55 px-2.5 py-1.5 text-right font-mono text-xs text-white focus:border-[#e6a38c] focus:outline-none"
                    />
                  </div>
                  <label className="flex cursor-pointer items-center gap-2.5 font-mono text-[11px] text-[#dfd8d2]">
                    <input
                      type="checkbox"
                      checked={applyZmin}
                      onChange={(e) => setApplyZmin(e.target.checked)}
                      className="h-4 w-4 accent-[#e6a38c]"
                    />
                    <span>
                      Aplicar altura mínima dos itens (z_mín
                      {activeData ? ` = ${fmtNum(activeData.pedido.z_min_cm, 1)} cm` : ""})
                    </span>
                  </label>
                </div>
              )}

              {heightMode === "fixed" && (
                <div className="mt-3 flex items-center justify-between gap-3 rounded-xl border border-white/10 bg-black/35 p-3.5">
                  <label
                    htmlFor="solver-fixed-h"
                    className="font-mono text-[11px] uppercase tracking-[0.12em] text-[#e5ded8]"
                  >
                    Altura fixa h (cm)
                  </label>
                  <input
                    id="solver-fixed-h"
                    type="number"
                    min={5}
                    max={150}
                    step={0.5}
                    value={fixedHeightCm}
                    onChange={(e) =>
                      setFixedHeightCm(Math.max(5, Number(e.target.value) || 18))
                    }
                    className="w-24 rounded-lg border border-white/15 bg-black/55 px-2.5 py-1.5 text-right font-mono text-xs text-white focus:border-[#e6a38c] focus:outline-none"
                  />
                </div>
              )}
            </div>

            {/* Perfil de Papelão */}
            <div className="mt-5 border-t border-white/10 pt-4">
              <p className="font-mono text-[10px] uppercase tracking-[0.18em] text-[#c7beb7]">
                Perfil de papelão ondulado (mercado BR)
              </p>
              <div className="mt-2 space-y-2">
                {(
                  [
                    {
                      price: 6.5,
                      title: "Onda Simples (Padrão)",
                      sub: "Uniforme · R$ 6,50/m²",
                    },
                    {
                      price: 11.8,
                      title: "Onda Dupla (Reforçado)",
                      sub: "Base reforçada + aba 15% · ~R$ 11,80/m²",
                    },
                    {
                      price: 18.5,
                      title: "Tripla Onda (Pesado)",
                      sub: "Industrial + aba 15% · ~R$ 18,50/m²",
                    },
                  ] as const
                ).map((op) => {
                  const active = Math.abs(cardboardPrice - op.price) < 0.05;
                  return (
                    <button
                      key={op.price}
                      type="button"
                      onClick={() => setCardboardPrice(op.price)}
                      className={`flex w-full items-center justify-between rounded-xl border px-3.5 py-2.5 text-left transition-colors ${
                        active
                          ? "border-[#e6a38c] bg-[#e6a38c]/18 text-white"
                          : "border-white/10 bg-black/40 text-[#dfd8d2] hover:border-white/30"
                      }`}
                    >
                      <span className="text-xs font-medium">{op.title}</span>
                      <span className="font-mono text-[11px] text-[#f2d0c2]">
                        {op.sub}
                      </span>
                    </button>
                  );
                })}
              </div>

              {pedidoTemPesadoOuFragil && (
                <p className="mt-2.5 rounded-lg border border-[#e6a38c]/35 bg-[#e6a38c]/10 px-3 py-2 font-mono text-[11px] text-[#f2d0c2]">
                  {cardboardPrice < 10
                    ? "Sugestão: há itens frágeis, pesados ou de construção neste pedido — recomenda-se Onda Dupla."
                    : "Reforço estrutural ativo para carga com itens frágeis, pesados ou de construção."}
                </p>
              )}
            </div>
          </div>
        </div>

        {/* COLUNA DIREITA: RESULTADOS REAIS + PROVA MATEMÁTICA */}
        <div className="flex flex-col gap-5 lg:col-span-7">
          {/* Painel de KPIs principais */}
          <div className="rounded-2xl border border-white/15 bg-black/45 p-6 backdrop-blur-md">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 pb-3.5">
              <span className="font-mono text-[11px] uppercase tracking-[0.22em] text-[#f2d0c2]">
                RESULTADO ANALÍTICO &amp; NUMÉRICO (POST /api/otimizar)
              </span>
              {activeData && (
                <span className="rounded-full border border-white/15 bg-black/45 px-3 py-1 font-mono text-[10px] uppercase tracking-[0.14em] text-[#e5ded8]">
                  {activeData.otimo.regime_curto}
                </span>
              )}
            </div>

            {/* 4 KPIs */}
            <div className="mt-5 grid gap-3.5 sm:grid-cols-2">
              <div className="rounded-xl border border-white/10 bg-black/40 px-4 py-4">
                <span className="font-mono text-[10px] uppercase tracking-[0.18em] text-[#c7beb7]">
                  Dimensões Ótimas (x · y · z)
                </span>
                <p className="mt-2 whitespace-nowrap font-mono text-base font-light tracking-tight text-white sm:text-lg">
                  {activeData
                    ? `${fmtNum(activeData.otimo.x_cm, 1)} × ${fmtNum(activeData.otimo.y_cm, 1)} × ${fmtNum(activeData.otimo.z_cm, 1)} cm`
                    : "—"}
                </p>
                <p className="mt-1 font-mono text-[11px] text-[#bdb4ad]">
                  {activeData
                    ? `Área material: ${fmtNum(activeData.otimo.area_material_m2, 4)} m²`
                    : "Aguardando cálculo"}
                </p>
              </div>

              <div className="rounded-xl border border-white/10 bg-black/40 px-4 py-4">
                <span className="font-mono text-[10px] uppercase tracking-[0.18em] text-[#c7beb7]">
                  Volume Consolidado (V)
                </span>
                <p className="mt-2 font-mono text-lg font-light text-white sm:text-xl">
                  {activeData ? `${fmtNum(activeData.pedido.volume_exigido_l, 2)} L` : "—"}
                </p>
                <p className="mt-1 font-mono text-[11px] text-[#bdb4ad]">
                  {activeData
                    ? `z_mín: ${fmtNum(activeData.pedido.z_min_cm, 1)} cm · z_máx: ${
                        activeData.pedido.z_max_cm !== null
                          ? `${fmtNum(activeData.pedido.z_max_cm, 1)} cm`
                          : "livre"
                      }`
                    : "—"}
                </p>
              </div>

              <div className="rounded-xl border border-white/10 bg-black/40 px-4 py-4">
                <span className="font-mono text-[10px] uppercase tracking-[0.18em] text-[#c7beb7]">
                  Custo Ótimo Unitário &amp; Lote ({batch.toLocaleString("pt-BR")})
                </span>
                <p className="mt-2 font-mono text-lg font-light text-white sm:text-xl">
                  {activeData ? fmtBRL(activeData.otimo.custo_unit) : "—"}
                </p>
                <p className="mt-1 font-mono text-[11px] text-[#bdb4ad]">
                  {activeData
                    ? `Lote: ${fmtBRL(activeData.otimo.custo_lote, 0)} · ${activeData.papelao.nome}`
                    : "—"}
                </p>
              </div>

              <div className="rounded-xl border border-[#e6a38c]/35 bg-[#e6a38c]/12 px-4 py-4">
                <span className="font-mono text-[10px] uppercase tracking-[0.18em] text-[#f2d0c2]">
                  Economia vs. Caixa Comum
                </span>
                <p className="mt-2 font-mono text-lg font-light text-[#e6a38c] sm:text-xl">
                  {activeData ? `${fmtNum(activeData.otimo.economia_pct, 2)}%` : "—"}
                </p>
                <p className="mt-1 font-mono text-[11px] text-[#ece5df]">
                  {activeData
                    ? `Comum: ${fmtBRL(activeData.otimo.custo_comum)} · Lote: -${fmtBRL(activeData.otimo.economia_lote, 0)}`
                    : "—"}
                </p>
              </div>
            </div>

            {activeData && (
              <p className="mt-4 rounded-xl border border-white/10 bg-black/35 px-4 py-3 text-xs leading-relaxed text-[#ece5df]">
                {activeData.otimo.regime_explicacao}
              </p>
            )}

            {/* Sub-navegação limpa das visualizações */}
            <div className="mt-5 flex flex-wrap items-center justify-between gap-2 border-t border-white/10 pt-4">
              <div className="flex flex-wrap gap-2">
                {(
                  [
                    { id: "resumo", label: "Projeção & Faces" },
                    { id: "sensibilidade", label: "Sensibilidade & Cenários" },
                  ] as const
                ).map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setResultTab(t.id)}
                    className={`rounded-full border px-4 py-1.5 font-mono text-[11px] uppercase tracking-[0.12em] transition-colors ${
                      resultTab === t.id
                        ? "border-[#f4ece6] bg-[#f4ece6] font-medium text-[#0c0a0d]"
                        : "border-white/15 bg-black/40 text-[#dfd8d2] hover:border-[#e6a38c]/60 hover:text-white"
                    }`}
                  >
                    {t.label}
                  </button>
                ))}
              </div>
              {activeData && (
                <a
                  href="#prova-matematica"
                  className="rounded-full border border-[#e6a38c]/45 bg-[#e6a38c]/12 px-3.5 py-1.5 font-mono text-[10px] uppercase tracking-[0.14em] text-[#f2d0c2] transition-colors hover:border-[#e6a38c] hover:text-white"
                >
                  Ir para Prova Matemática ↓
                </a>
              )}
            </div>

            {/* ABA 1: PROJEÇÃO ISOMÉTRICA + DECOMPOSIÇÃO POR FACE */}
            {activeData && resultTab === "resumo" && (
              <div className="mt-5 space-y-5">
                <div className="flex flex-col items-center justify-center rounded-xl border border-white/10 bg-black/35 p-4">
                  <IsometricBoxSvg
                    xCm={activeData.otimo.x_cm}
                    yCm={activeData.otimo.y_cm}
                    zCm={activeData.otimo.z_cm}
                  />
                </div>

                <div>
                  <p className="font-mono text-[10px] uppercase tracking-[0.18em] text-[#c7beb7]">
                    Decomposição de custo por face
                  </p>
                  <div className="mt-2.5 space-y-2.5">
                    {activeData.decomposicao_faces.map((face) => (
                      <div
                        key={face.nome}
                        className="rounded-xl border border-white/10 bg-black/35 px-4 py-3"
                      >
                        <div className="flex items-center justify-between font-mono text-xs text-[#f4f0eb]">
                          <span>{face.nome}</span>
                          <span>
                            {fmtBRL(face.custo)} ({fmtNum(face.pct, 1)}%)
                          </span>
                        </div>
                        <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-white/10">
                          <div
                            className="h-full rounded-full bg-[#e6a38c]"
                            style={{ width: `${Math.min(100, Math.max(2, face.pct))}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}

            {/* ABA 2: SENSIBILIDADE & COMPARATIVO DE CENÁRIOS */}
            {activeData && resultTab === "sensibilidade" && (
              <div className="mt-5 space-y-5">
                <div className="grid gap-4">
                  <GlassLineChart
                    title="Curva de Custo C(x) na Altura Ótima"
                    points={activeData.curvas.cx.map((pt) => ({ x: pt.x_cm, y: pt.custo }))}
                    xOpt={activeData.otimo.x_cm}
                    yOpt={activeData.otimo.custo_unit}
                    optLabel={`x* = ${fmtNum(activeData.otimo.x_cm, 1)} cm`}
                  />
                  <GlassLineChart
                    title="Sensibilidade do Custo Ótimo à Altura z"
                    points={activeData.curvas.cz.map((pt) => ({ x: pt.z_cm, y: pt.custo }))}
                    xOpt={activeData.otimo.z_cm}
                    yOpt={activeData.otimo.custo_unit}
                    optLabel={`z* = ${fmtNum(activeData.otimo.z_cm, 1)} cm`}
                  />
                </div>

                <div className="overflow-x-auto rounded-xl border border-white/10 bg-black/35">
                  <table className="w-full border-collapse text-left font-mono text-xs">
                    <thead>
                      <tr className="border-b border-white/15 bg-black/45 text-[10px] uppercase tracking-[0.14em] text-[#f2d0c2]">
                        <th className="px-3.5 py-2.5">Cenário</th>
                        <th className="px-3.5 py-2.5 text-right">Dimensões (cm)</th>
                        <th className="px-3.5 py-2.5 text-right">Área (m²)</th>
                        <th className="px-3.5 py-2.5 text-right">Unit.</th>
                        <th className="px-3.5 py-2.5 text-right">
                          Lote {batch.toLocaleString("pt-BR")}
                        </th>
                        <th className="px-3.5 py-2.5 text-right">Delta</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-white/10">
                      {activeData.cenarios.map((cen, idx) => (
                        <tr
                          key={cen.nome}
                          className={idx === 0 ? "bg-[#e6a38c]/12 text-white" : "text-[#dfd8d2]"}
                        >
                          <td className="px-3.5 py-2.5">
                            <span className="block font-medium">{cen.nome}</span>
                            <span className="text-[10px] text-[#bdb4ad]">{cen.regime}</span>
                          </td>
                          <td className="whitespace-nowrap px-3.5 py-2.5 text-right">
                            {fmtNum(cen.x_cm, 1)}×{fmtNum(cen.y_cm, 1)}×{fmtNum(cen.z_cm, 1)}
                          </td>
                          <td className="whitespace-nowrap px-3.5 py-2.5 text-right">
                            {fmtNum(cen.area_material_m2, 3)}
                          </td>
                          <td className="whitespace-nowrap px-3.5 py-2.5 text-right">
                            {fmtBRL(cen.custo_unit)}
                          </td>
                          <td className="whitespace-nowrap px-3.5 py-2.5 text-right">
                            {fmtBRL(cen.custo_lote, 0)}
                          </td>
                          <td className="whitespace-nowrap px-3.5 py-2.5 text-right text-[#e6a38c]">
                            {Math.abs(cen.variacao_pct) < 0.05
                              ? "0,0%"
                              : `${cen.variacao_pct > 0 ? "+" : ""}${fmtNum(cen.variacao_pct, 1)}%`}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

          </div>
        </div>
      </div>

      {/* SEÇÃO FULL-WIDTH: PROVA MATEMÁTICA COMPLETA (CÁLCULO II — 4 BLOCOS EM KATEX) */}
      {activeData && (
        <MathProofPanel
          numSkus={order.length}
          pedido={activeData.pedido}
          papelao={activeData.papelao}
          otimo={activeData.otimo}
          prova={activeData.prova}
        />
      )}
    </div>
  );
}
