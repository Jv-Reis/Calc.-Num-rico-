"""
============================================================================
 CALCULO NUMERICO I - TRABALHO DA 3a UNIDADE
 Estimativa da extensao de uma pista de corrida a partir de dados de
 velocidade medidos por radar.

 Topicos implementados:
   1. Interpolacao polinomial - Lagrange e Newton (diferencas divididas)
   2. Estimativa de v(t) em pontos nao tabelados (ex.: t = 15 s)
   3. Ajuste por minimos quadrados - polinomios de grau 2 e 3
   4. Integracao numerica dos dados discretos:
        - Regra dos Trapezios composta
        - Regra de Simpson 1/3 composta
   5. Integracao dos polinomios obtidos (interpolacao e minimos quadrados)
   6. Comparacao de todos os resultados

 Autor: (preencher)
 Disciplina: Calculo Numerico I - UFS
============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 0. DADOS DO PROBLEMA
# ---------------------------------------------------------------------------
t = np.array([0, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84], dtype=float)
v = np.array([124, 134, 148, 156, 147, 133, 121, 109, 99, 85, 78, 89, 104, 116, 123],
             dtype=float)

n_pontos = len(t)
h = t[1] - t[0]          # espacamento uniforme entre as medicoes (6 s)
T_total = t[-1] - t[0]   # tempo total de uma volta (84 s)

print("=" * 78)
print("DADOS")
print("=" * 78)
for ti, vi in zip(t, v):
    print(f"  t = {ti:5.1f} s   v(t) = {vi:6.1f} pes/s")
print(f"\nNumero de pontos: {n_pontos}   |   h = {h} s   |   tempo total = {T_total} s\n")


# ---------------------------------------------------------------------------
# 1. INTERPOLACAO POLINOMIAL - FORMA DE LAGRANGE
# ---------------------------------------------------------------------------
def lagrange_interp(x_dados, y_dados, x_eval):
    """
    Avalia o polinomio interpolador de Lagrange (grau n-1, n = numero de
    pontos) em um ponto x_eval (escalar ou array).

        P(x) = sum_i [ y_i * L_i(x) ]
        L_i(x) = prod_{j != i} (x - x_j) / (x_i - x_j)
    """
    x_dados = np.asarray(x_dados, dtype=float)
    y_dados = np.asarray(y_dados, dtype=float)
    x_eval = np.atleast_1d(np.asarray(x_eval, dtype=float))

    n = len(x_dados)
    resultado = np.zeros_like(x_eval)

    for i in range(n):
        Li = np.ones_like(x_eval)
        for j in range(n):
            if j != i:
                Li *= (x_eval - x_dados[j]) / (x_dados[i] - x_dados[j])
        resultado += y_dados[i] * Li

    return resultado if resultado.size > 1 else resultado[0]


# ---------------------------------------------------------------------------
# 2. INTERPOLACAO POLINOMIAL - FORMA DE NEWTON (DIFERENCAS DIVIDIDAS)
# ---------------------------------------------------------------------------
def newton_dif_divididas(x_dados, y_dados):
    """
    Monta a tabela de diferencas divididas e devolve o vetor de
    coeficientes f[x0], f[x0,x1], f[x0,x1,x2], ... usados no polinomio
    de Newton.
    """
    n = len(x_dados)
    tabela = np.zeros((n, n))
    tabela[:, 0] = y_dados

    for j in range(1, n):
        for i in range(n - j):
            tabela[i, j] = (tabela[i + 1, j - 1] - tabela[i, j - 1]) / \
                           (x_dados[i + j] - x_dados[i])

    coeficientes = tabela[0, :]   # f[x0], f[x0,x1], f[x0,x1,x2], ...
    return coeficientes, tabela


def newton_interp(x_dados, coeficientes, x_eval):
    """
    Avalia o polinomio de Newton usando o esquema de Horner:

        P(x) = c0 + (x-x0)[c1 + (x-x1)[c2 + (x-x2)[...]]]
    """
    x_dados = np.asarray(x_dados, dtype=float)
    x_eval = np.atleast_1d(np.asarray(x_eval, dtype=float))
    n = len(coeficientes)

    resultado = np.full_like(x_eval, coeficientes[-1])
    for k in range(n - 2, -1, -1):
        resultado = resultado * (x_eval - x_dados[k]) + coeficientes[k]

    return resultado if resultado.size > 1 else resultado[0]


coef_newton, tabela_dd = newton_dif_divididas(t, v)

print("=" * 78)
print("1-2. INTERPOLACAO POLINOMIAL (Lagrange e Newton) e ESTIMATIVA EM t = 15 s")
print("=" * 78)

t_teste = 15.0
v_lagrange_15 = lagrange_interp(t, v, t_teste)
v_newton_15 = newton_interp(t, coef_newton, t_teste)

print(f"  v(15)  [Lagrange] = {v_lagrange_15:.4f} pes/s")
print(f"  v(15)  [Newton]   = {v_newton_15:.4f} pes/s")
print(f"  Diferenca entre os metodos: {abs(v_lagrange_15 - v_newton_15):.2e} "
      f"(devem coincidir, pois e o MESMO polinomio escrito de formas diferentes)\n")

# malha fina para plotar a curva interpolada
t_fino = np.linspace(t[0], t[-1], 1000)
v_lagrange_fino = lagrange_interp(t, v, t_fino)
v_newton_fino = newton_interp(t, coef_newton, t_fino)


# ---------------------------------------------------------------------------
# 3. AJUSTE POR MINIMOS QUADRADOS (GRAU 2 e GRAU 3)
# ---------------------------------------------------------------------------
def minimos_quadrados(x_dados, y_dados, grau):
    """
    Resolve o sistema normal (A^T A) c = A^T y para obter os coeficientes
    do polinomio de minimos quadrados de grau 'grau'.
    Retorna os coeficientes na ordem [c0, c1, ..., c_grau], tal que
        P(x) = c0 + c1*x + c2*x^2 + ... + c_grau * x^grau
    """
    x_dados = np.asarray(x_dados, dtype=float)
    y_dados = np.asarray(y_dados, dtype=float)

    # Matriz de Vandermonde (cada coluna eh x^0, x^1, ..., x^grau)
    A = np.vander(x_dados, N=grau + 1, increasing=True)

    # Sistema normal
    ATA = A.T @ A
    ATy = A.T @ y_dados
    coef = np.linalg.solve(ATA, ATy)

    return coef  # ordem crescente: c0, c1, c2, ...


def avalia_poli(coef_crescente, x_eval):
    """Avalia um polinomio cujos coeficientes estao em ordem crescente
    (c0 + c1 x + c2 x^2 + ...) usando Horner."""
    x_eval = np.asarray(x_eval, dtype=float)
    resultado = np.zeros_like(x_eval)
    for c in reversed(coef_crescente):
        resultado = resultado * x_eval + c
    return resultado


coef_mq2 = minimos_quadrados(t, v, grau=2)
coef_mq3 = minimos_quadrados(t, v, grau=3)

print("=" * 78)
print("3. AJUSTE POR MINIMOS QUADRADOS")
print("=" * 78)
print("  Polinomio grau 2: P2(t) = "
      f"{coef_mq2[0]:.6f} + {coef_mq2[1]:.6f} t + {coef_mq2[2]:.6f} t^2")
print("  Polinomio grau 3: P3(t) = "
      f"{coef_mq3[0]:.6f} + {coef_mq3[1]:.6f} t + {coef_mq3[2]:.6f} t^2 "
      f"+ {coef_mq3[3]:.6f} t^3")

# erro quadratico (SQR) de cada ajuste, para comparar com a interpolacao
v_mq2_nos = avalia_poli(coef_mq2, t)
v_mq3_nos = avalia_poli(coef_mq3, t)
sqr2 = np.sum((v - v_mq2_nos) ** 2)
sqr3 = np.sum((v - v_mq3_nos) ** 2)
print(f"  Soma dos quadrados dos residuos (grau 2): {sqr2:.4f}")
print(f"  Soma dos quadrados dos residuos (grau 3): {sqr3:.4f}")
print(f"  v(15) [MQ grau 2] = {avalia_poli(coef_mq2, t_teste):.4f} pes/s")
print(f"  v(15) [MQ grau 3] = {avalia_poli(coef_mq3, t_teste):.4f} pes/s\n")

v_mq2_fino = avalia_poli(coef_mq2, t_fino)
v_mq3_fino = avalia_poli(coef_mq3, t_fino)


# ---------------------------------------------------------------------------
# 4. INTEGRACAO NUMERICA DOS DADOS DISCRETOS
# ---------------------------------------------------------------------------
def trapezio_composto(y, h):
    """
    Regra dos Trapezios composta para pontos igualmente espacados.
        I = h/2 * [ y0 + 2*(y1+...+y_{n-1}) + yn ]
    """
    n = len(y) - 1  # numero de subintervalos
    soma = y[0] + y[-1] + 2.0 * np.sum(y[1:-1])
    return (h / 2.0) * soma


def simpson_1_3_composto(y, h):
    """
    Regra de Simpson 1/3 composta. Exige numero PAR de subintervalos
    (numero IMPAR de pontos).
        I = h/3 * [ y0 + 4*sum(impares) + 2*sum(pares internos) + yn ]
    """
    n = len(y) - 1
    if n % 2 != 0:
        raise ValueError("Simpson 1/3 composto exige um numero par de "
                          "subintervalos (numero impar de pontos).")
    soma_impares = np.sum(y[1:-1:2])   # indices 1, 3, 5, ...
    soma_pares = np.sum(y[2:-1:2])     # indices 2, 4, 6, ...
    return (h / 3.0) * (y[0] + y[-1] + 4.0 * soma_impares + 2.0 * soma_pares)


I_trapezio_dados = trapezio_composto(v, h)
I_simpson_dados = simpson_1_3_composto(v, h)

print("=" * 78)
print("4. INTEGRACAO NUMERICA - DADOS DISCRETOS (distancia = extensao da pista)")
print("=" * 78)
print(f"  Numero de subintervalos: {n_pontos - 1} (par -> Simpson 1/3 aplicavel)")
print(f"  Trapezios composto : {I_trapezio_dados:.4f} pes")
print(f"  Simpson 1/3 composto: {I_simpson_dados:.4f} pes\n")


# ---------------------------------------------------------------------------
# 5. INTEGRACAO DOS POLINOMIOS (INTERPOLACAO e MINIMOS QUADRADOS)
# ---------------------------------------------------------------------------
# 5a. Integral do polinomio interpolador (Lagrange/Newton sao o MESMO
#     polinomio). Para integra-lo analiticamente, reconstruimos os seus
#     coeficientes em potencias de t com numpy (a partir dos pontos),
#     que e equivalente a expandir a forma de Lagrange/Newton.
coef_interp_decres = np.polyfit(t, v, deg=n_pontos - 1)   # ordem decrescente
poli_interp = np.poly1d(coef_interp_decres)
poli_interp_integral = poli_interp.integ()                # antiderivada
I_poli_interpolador = poli_interp_integral(t[-1]) - poli_interp_integral(t[0])

# 5b. Integral dos polinomios de minimos quadrados (grau 2 e grau 3) -
#     aqui a antiderivada e direta, pois temos poucos coeficientes.
def integra_poli_crescente(coef_crescente, a, b):
    """Integral definida de a a b de um polinomio com coeficientes em
    ordem crescente (c0 + c1 x + c2 x^2 + ...)."""
    integral_coef = [c / (k + 1) for k, c in enumerate(coef_crescente)]
    def F(x):
        s = 0.0
        for k, c in enumerate(integral_coef):
            s += c * x ** (k + 1)
        return s
    return F(b) - F(a)


I_mq2 = integra_poli_crescente(coef_mq2, t[0], t[-1])
I_mq3 = integra_poli_crescente(coef_mq3, t[0], t[-1])

print("=" * 78)
print("5. INTEGRACAO DOS POLINOMIOS AJUSTADOS")
print("=" * 78)
print(f"  Integral do polinomio interpolador (grau {n_pontos-1}): "
      f"{I_poli_interpolador:.4f} pes")
print(f"  Integral do polinomio de minimos quadrados (grau 2)  : {I_mq2:.4f} pes")
print(f"  Integral do polinomio de minimos quadrados (grau 3)  : {I_mq3:.4f} pes\n")


# ---------------------------------------------------------------------------
# 6. TABELA-RESUMO COMPARATIVA
# ---------------------------------------------------------------------------
print("=" * 78)
print("6. RESUMO COMPARATIVO - EXTENSAO ESTIMADA DA PISTA")
print("=" * 78)
resumo = [
    ("Trapezios composto (dados discretos)", I_trapezio_dados),
    ("Simpson 1/3 composto (dados discretos)", I_simpson_dados),
    (f"Integral do polinomio interpolador (grau {n_pontos-1})", I_poli_interpolador),
    ("Integral do polinomio MQ grau 2", I_mq2),
    ("Integral do polinomio MQ grau 3", I_mq3),
]
for nome, valor in resumo:
    print(f"  {nome:<48s}: {valor:10.4f} pes")

media = np.mean([v for _, v in resumo])
print(f"\n  Media dos 5 metodos: {media:.4f} pes")
print(f"  (1 pe = 0.3048 m  ->  {media*0.3048:.2f} m)\n")


# ---------------------------------------------------------------------------
# 7. GRAFICOS
# ---------------------------------------------------------------------------
fig, axs = plt.subplots(2, 2, figsize=(13, 9))

# (a) Interpolacao (Lagrange/Newton sao identicas) vs pontos medidos
axs[0, 0].plot(t_fino, v_lagrange_fino, label="Polinomio interpolador "
               f"(grau {n_pontos-1})", color="tab:blue")
axs[0, 0].scatter(t, v, color="black", zorder=5, label="Dados medidos")
axs[0, 0].scatter([t_teste], [v_lagrange_15], color="red", zorder=6,
                   marker="x", s=80, label=f"Estimativa em t=15s "
                   f"({v_lagrange_15:.1f})")
axs[0, 0].set_title("Interpolacao polinomial (Lagrange = Newton)")
axs[0, 0].set_xlabel("t (s)")
axs[0, 0].set_ylabel("v(t) (pes/s)")
axs[0, 0].legend(fontsize=8)
axs[0, 0].grid(alpha=0.3)

# (b) Minimos quadrados grau 2 e 3 vs dados
axs[0, 1].scatter(t, v, color="black", zorder=5, label="Dados medidos")
axs[0, 1].plot(t_fino, v_mq2_fino, label="MQ grau 2", color="tab:green")
axs[0, 1].plot(t_fino, v_mq3_fino, label="MQ grau 3", color="tab:orange")
axs[0, 1].set_title("Ajuste por Minimos Quadrados")
axs[0, 1].set_xlabel("t (s)")
axs[0, 1].set_ylabel("v(t) (pes/s)")
axs[0, 1].legend(fontsize=8)
axs[0, 1].grid(alpha=0.3)

# (c) Comparacao geral: dados, interpolacao e MQ no mesmo grafico
axs[1, 0].scatter(t, v, color="black", zorder=5, label="Dados medidos")
axs[1, 0].plot(t_fino, v_lagrange_fino, label="Interpolacao", color="tab:blue")
axs[1, 0].plot(t_fino, v_mq2_fino, label="MQ grau 2", color="tab:green",
               linestyle="--")
axs[1, 0].plot(t_fino, v_mq3_fino, label="MQ grau 3", color="tab:orange",
               linestyle="--")
axs[1, 0].set_title("Comparacao geral das aproximacoes de v(t)")
axs[1, 0].set_xlabel("t (s)")
axs[1, 0].set_ylabel("v(t) (pes/s)")
axs[1, 0].legend(fontsize=8)
axs[1, 0].grid(alpha=0.3)

# (d) Barras comparando a extensao estimada por cada metodo
nomes_curtos = ["Trapezio", "Simpson 1/3", "Interp.", "MQ grau2", "MQ grau3"]
valores = [v for _, v in resumo]
cores = ["tab:gray", "tab:purple", "tab:blue", "tab:green", "tab:orange"]
axs[1, 1].bar(nomes_curtos, valores, color=cores)
axs[1, 1].set_title("Extensao estimada da pista por metodo (pes)")
axs[1, 1].set_ylabel("Distancia (pes)")
for i, val in enumerate(valores):
    axs[1, 1].text(i, val + 1, f"{val:.1f}", ha="center", fontsize=8)
axs[1, 1].grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("graficos_trabalho.png", dpi=150)
print("Graficos salvos em: graficos_trabalho.png")