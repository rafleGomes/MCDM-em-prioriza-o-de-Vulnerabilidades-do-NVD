import argparse
import numpy as np
import pandas as pd

CRITERIOS = [
    "C1_Gravidade",
    "C2_Facilidade_exploracao",
    "C3_Confidencialidade",
    "C4_Integridade",
    "C5_Disponibilidade",
]

# Pesos iniciais iguais; substitua por pesos justificados no trabalho.
PESOS = np.array([0.20, 0.20, 0.20, 0.20, 0.20], dtype=float)


def preparar_matriz(df, usar_c1=True):
    criterios = CRITERIOS if usar_c1 else CRITERIOS[1:]
    pesos = PESOS if usar_c1 else PESOS[1:]

    faltantes = [c for c in criterios if c not in df.columns]
    if faltantes:
        raise ValueError(f"Colunas ausentes no CSV: {faltantes}")

    tabela = df[criterios].apply(pd.to_numeric, errors="coerce")
    if tabela.isna().any().any():
        raise ValueError("Há valores ausentes ou não numéricos nos critérios.")

    X = tabela.to_numpy(dtype=float)
    if not np.isfinite(X).all() or (X < 0).any():
        raise ValueError("A matriz deve conter somente números finitos não negativos.")

    # Critérios constantes não distinguem as alternativas e são retirados.
    ativos = [j for j in range(X.shape[1]) if not np.allclose(X[:, j], X[0, j])]
    removidos = [criterios[j] for j in range(len(criterios)) if j not in ativos]
    if not ativos:
        raise ValueError("Todos os critérios são constantes.")

    X = X[:, ativos]
    criterios_ativos = [criterios[j] for j in ativos]
    pesos = pesos[ativos]
    pesos = pesos / pesos.sum()
    return X, criterios_ativos, pesos, removidos


def topsis(X, pesos):
    """TOPSIS para critérios de benefício: maior coeficiente é melhor."""
    norma = np.sqrt((X ** 2).sum(axis=0))
    R = np.divide(X, norma, out=np.zeros_like(X), where=norma != 0)
    V = R * pesos
    ideal = V.max(axis=0)
    anti_ideal = V.min(axis=0)
    d_ideal = np.sqrt(((V - ideal) ** 2).sum(axis=1))
    d_anti = np.sqrt(((V - anti_ideal) ** 2).sum(axis=1))
    soma = d_ideal + d_anti
    return np.divide(d_anti, soma, out=np.full_like(soma, 0.5), where=soma != 0)


def marcos(X, pesos):
    """MARCOS clássico para critérios de benefício."""
    ideal = X.max(axis=0)
    anti = X.min(axis=0)

    N = np.divide(X, ideal, out=np.ones_like(X), where=ideal != 0)
    N_anti = np.divide(anti, ideal, out=np.ones_like(ideal), where=ideal != 0)

    S = (N * pesos).sum(axis=1)
    S_anti = (N_anti * pesos).sum()
    S_ideal = pesos.sum()

    if np.isclose(S_anti, 0) or np.isclose(S_ideal, 0):
        raise ValueError(
            "MARCOS ficou indefinido: a soma ponderada da referência anti-ideal "
            "ou ideal é zero. Verifique os dados/critério ou a formulação adotada."
        )

    K_menos = S / S_anti
    K_mais = S / S_ideal

    soma_k = K_mais + K_menos
    f_k_mais = K_menos / soma_k
    f_k_menos = K_mais / soma_k

    denominador = (
        1
        + (1 - f_k_mais) / f_k_mais
        + (1 - f_k_menos) / f_k_menos
    )
    return (K_mais + K_menos) / denominador


def waspas(X, pesos, lamb=0.5):
    """WASPAS: combinação WSM + WPM; lambda padrão 0,5."""
    if not 0 <= lamb <= 1:
        raise ValueError("lambda deve estar entre 0 e 1.")

    maximos = X.max(axis=0)
    R = np.divide(X, maximos, out=np.ones_like(X), where=maximos != 0)
    Q1 = (R * pesos).sum(axis=1)              # WSM
    Q2 = np.prod(np.power(R, pesos), axis=1)  # WPM
    return lamb * Q1 + (1 - lamb) * Q2


def executar(caminho_csv, saida, usar_c1=True, lamb=0.5):
    df = pd.read_csv(caminho_csv, encoding="utf-8-sig")
    X, criterios, pesos, removidos = preparar_matriz(df, usar_c1)

    print("Critérios utilizados:", criterios)
    print("Pesos normalizados:", dict(zip(criterios, pesos.round(4))))
    if removidos:
        print("Critérios constantes removidos:", removidos)

    resultado = df.copy()
    resultado["TOPSIS"] = topsis(X, pesos)
    try:
        resultado["MARCOS"] = marcos(X, pesos)
    except ValueError as erro:
        resultado["MARCOS"] = np.nan
        print(f"\nAviso: MARCOS não foi calculado: {erro}")

    resultado["WASPAS"] = waspas(X, pesos, lamb)

    for metodo in ["TOPSIS", "MARCOS", "WASPAS"]:
        coluna_posicao = f"Posicao_{metodo}"
        if resultado[metodo].notna().all():
            resultado[coluna_posicao] = (
                resultado[metodo].rank(ascending=False, method="min").astype(int)
            )
        else:
            resultado[coluna_posicao] = pd.NA

    resultado.to_csv(saida, index=False, encoding="utf-8-sig")
    colunas = [
        c for c in [
            "CVE", "TOPSIS", "Posicao_TOPSIS",
            "MARCOS", "Posicao_MARCOS",
            "WASPAS", "Posicao_WASPAS"
        ] if c in resultado.columns
    ]
    print("\nPrévia do ranking:")
    print(resultado.sort_values("Posicao_TOPSIS")[colunas].head(10).to_string(index=False))
    print(f"\nArquivo completo salvo em: {saida}")
    return resultado


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Executa TOPSIS, MARCOS e WASPAS no CSV de CVEs do NVD."
    )
    parser.add_argument("csv", help="CSV gerado pelo conversor do NVD")
    parser.add_argument("-o", "--saida", default="ranking_mcdm_nvd.csv")
    parser.add_argument("--sem-c1", action="store_true",
                        help="Executa análise alternativa sem gravidade (C1)")
    parser.add_argument("--lambda-waspas", type=float, default=0.5)
    args = parser.parse_args()

    executar(args.csv, args.saida, not args.sem_c1, args.lambda_waspas)
