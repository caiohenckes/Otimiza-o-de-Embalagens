import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize


def custo_total(x: float, y: float, z: float, custo_m2: float) -> float:
    """Custo total de uma caixa fechada com custo uniforme por m²."""
    area_total = 2.0 * (x * y + x * z + y * z)
    return custo_m2 * area_total


def resolver_analitico(v0: float, z_max: float, custo_m2: float) -> dict:
    """Solução analítica para o cubo irrestrito e para o caso restrito por z <= z_max."""
    lado_cubo = v0 ** (1.0 / 3.0)
    custo_cubo = custo_total(lado_cubo, lado_cubo, lado_cubo, custo_m2)

    if z_max >= lado_cubo:
        x_opt = y_opt = z_opt = lado_cubo
        regime = "Restrição de altura inativa (cubo viável)"
    else:
        z_opt = z_max
        x_opt = y_opt = np.sqrt(v0 / z_max)
        regime = "Restrição de altura ativa (base quadrada)"

    custo_opt = custo_total(x_opt, y_opt, z_opt, custo_m2)

    return {
        "regime": regime,
        "lado_cubo": lado_cubo,
        "custo_cubo": custo_cubo,
        "x_opt": x_opt,
        "y_opt": y_opt,
        "z_opt": z_opt,
        "custo_opt": custo_opt,
    }


def hessiana_reduzida_xy(x: float, y: float, v0: float, custo_m2: float) -> np.ndarray:
    """
    Hessiana de F(x, y) = 2*c*(x*y + V0/y + V0/x) obtida substituindo z = V0/(x*y).
    Útil para verificar curvatura/mínimo na parametrização (x, y).
    """
    f_xx = 2.0 * custo_m2 * (2.0 * v0 / (x**3))
    f_yy = 2.0 * custo_m2 * (2.0 * v0 / (y**3))
    f_xy = 2.0 * custo_m2 * 1.0
    return np.array([[f_xx, f_xy], [f_xy, f_yy]])


def resolver_numerico(v0: float, z_max: float, custo_m2: float) -> dict:
    """Otimização numérica com SLSQP respeitando x*y*z = V0 e z <= z_max."""
    def obj(vars_3d):
        x, y, z = vars_3d
        return custo_total(x, y, z, custo_m2)

    restricoes = [
        {"type": "eq", "fun": lambda vars_3d: vars_3d[0] * vars_3d[1] * vars_3d[2] - v0},
        {"type": "ineq", "fun": lambda vars_3d: z_max - vars_3d[2]},  # z_max - z >= 0
    ]

    # Dimensões mínimas de 1 cm (0.01 m) para evitar degeneração numérica
    limites = [(0.01, 10.0), (0.01, 10.0), (0.01, z_max)]
    chute_inicial = [0.40, 0.40, min(0.40, z_max)]

    resultado = minimize(
        obj,
        x0=chute_inicial,
        method="SLSQP",
        bounds=limites,
        constraints=restricoes,
        options={"ftol": 1e-12, "maxiter": 500},
    )

    x_num, y_num, z_num = resultado.x
    return {
        "sucesso": resultado.success,
        "mensagem": resultado.message,
        "x_num": x_num,
        "y_num": y_num,
        "z_num": z_num,
        "custo_num": resultado.fun,
        "volume_obtido": x_num * y_num * z_num,
    }


def gerar_graficos(v0: float, z_max: float, custo_m2: float, analitico: dict) -> None:
    """Gera gráficos de custo na fronteira ativa e de sensibilidade ao limite de altura."""
    # 1. Custo em função de x na fronteira ativa z = z_max e y = V0 / (x * z_max)
    x_vals = np.linspace(0.20, 1.20, 400)
    y_vals = v0 / (x_vals * z_max)
    c_fronteira = np.array([custo_total(x, y, z_max, custo_m2) for x, y in zip(x_vals, y_vals)])

    x_opt = analitico["x_opt"]
    c_opt = analitico["custo_opt"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x_vals * 100, c_fronteira, label=f"Custo na fronteira (z = {z_max*100:.0f} cm)")
    ax.scatter([x_opt * 100], [c_opt], zorder=5, label=f"Ótimo: x = y = {x_opt*100:.1f} cm (R$ {c_opt:.2f})")
    ax.set_title("Custo vs. Comprimento x na Fronteira Ativa (64 L, z_max = 25 cm)")
    ax.set_xlabel("Comprimento x (cm)  [com y = V0 / (x · z_max)]")
    ax.set_ylabel("Custo Total (R$)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig("custo_base_quadrada.png", dpi=150)
    plt.close(fig)

    # 2. Sensibilidade variando z_max de 15 cm a 50 cm
    z_max_grid = np.linspace(0.15, 0.50, 200)
    custos_grid = [resolver_analitico(v0, zm, custo_m2)["custo_opt"] for zm in z_max_grid]
    lado_cubo = analitico["lado_cubo"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(z_max_grid * 100, custos_grid, label="Custo ótimo com limite z_max")
    ax.axvline(lado_cubo * 100, linestyle=":", label=f"Altura do cubo irrestrito ({lado_cubo*100:.1f} cm)")
    ax.scatter([z_max * 100], [analitico["custo_opt"]], zorder=5, label=f"Caso atual ({z_max*100:.0f} cm)")
    ax.set_title("Sensibilidade do Custo Ótimo ao Limite de Altura z_max")
    ax.set_xlabel("Altura Máxima Permitida z_max (cm)")
    ax.set_ylabel("Custo Ótimo (R$)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig("sensibilidade_altura.png", dpi=150)
    plt.close(fig)


def main():
    # Parâmetros do problema
    volume_litros = 64.0
    v0 = volume_litros / 1000.0  # 64 L = 0.064 m³ (1 cm³ = 1 mL -> 1000 cm³ = 1 L -> 0.001 m³)
    z_max = 0.25                 # 25 cm = 0.25 m
    custo_m2 = 12.0              # Exemplo: R$ 12,00 por m² de papelão

    # Caso base ilustrativo fora do ótimo (ex.: caixa alongada 0.80 m x 0.40 m x 0.20 m = 0.064 m³)
    x_base, y_base, z_base = 0.80, 0.40, 0.20
    custo_base = custo_total(x_base, y_base, z_base, custo_m2)

    ana = resolver_analitico(v0, z_max, custo_m2)
    num = resolver_numerico(v0, z_max, custo_m2)

    economia_abs = custo_base - ana["custo_opt"]
    economia_pct = (economia_abs / custo_base) * 100.0

    print("=== RESUMO DO MODELO (V0 = 64 L = 0.064 m³, z_max = 0.25 m) ===")
    print(f"Regime: {ana['regime']}")
    print(f"Cubo teórico (sem limite de altura): lado = {ana['lado_cubo']*100:.2f} cm | Custo = R$ {ana['custo_cubo']:.4f}\n")

    print("--- Comparação Analítico vs. Numérico (SLSQP) ---")
    print(f"Analítico -> x={ana['x_opt']*100:.4f} cm, y={ana['y_opt']*100:.4f} cm, z={ana['z_opt']*100:.4f} cm | Custo = R$ {ana['custo_opt']:.4f}")
    print(f"Numérico  -> x={num['x_num']*100:.4f} cm, y={num['y_num']*100:.4f} cm, z={num['z_num']*100:.4f} cm | Custo = R$ {num['custo_num']:.4f}")
    print(f"Volume numérico obtido: {num['volume_obtido']*1000:.4f} L (sucesso={num['sucesso']})\n")

    print("--- Comparação com Caso Base (80 cm x 40 cm x 20 cm) ---")
    print(f"Custo base: R$ {custo_base:.4f}")
    print(f"Custo ótimo: R$ {ana['custo_opt']:.4f}")
    print(f"Economia: R$ {economia_abs:.4f} ({economia_pct:.2f}%)\n")

    hess = hessiana_reduzida_xy(ana["lado_cubo"], ana["lado_cubo"], v0, custo_m2)
    print("Hessiana reduzida F(x, y) avaliada no cubo (x=y=40 cm):")
    print(hess)
    print(f"Determinante da Hessiana: {np.linalg.det(hess):.4f}")

    gerar_graficos(v0, z_max, custo_m2, ana)
    print("\nGráficos salvos: 'custo_base_quadrada.png' e 'sensibilidade_altura.png'.")


if __name__ == "__main__":
    main()