import argparse
from pathlib import Path
import numpy as np
import pandas as pd

CRITERIOS = [
    'C1_Gravidade', 'C2_Facilidade_exploracao',
    'C3_Confidencialidade', 'C4_Integridade', 'C5_Disponibilidade'
]


def carregar_matriz(caminho, usar_c1=True):
    df = pd.read_csv(caminho, encoding='utf-8-sig')
    criterios = CRITERIOS if usar_c1 else CRITERIOS[1:]
    faltantes = [c for c in criterios if c not in df.columns]
    if faltantes:
        raise ValueError(f'Colunas ausentes: {faltantes}')
    tabela = df[criterios].apply(pd.to_numeric, errors='coerce')
    if tabela.isna().any().any():
        raise ValueError('Há valores ausentes ou não numéricos nos critérios.')
    X = tabela.to_numpy(dtype=float)
    if not np.isfinite(X).all() or (X < 0).any():
        raise ValueError('Os critérios devem ser finitos e não negativos.')
    ativos = [j for j in range(
        X.shape[1]) if not np.allclose(X[:, j], X[0, j])]
    removidos = [criterios[j]
                 for j in range(len(criterios)) if j not in ativos]
    if not ativos:
        raise ValueError('Todos os critérios são constantes.')
    return df, X[:, ativos], [criterios[j] for j in ativos], removidos


def pesos_entropia(X):
    n = X.shape[0]
    if n < 2:
        raise ValueError('São necessárias pelo menos duas alternativas.')
    soma = X.sum(axis=0)
    P = np.divide(X, soma, out=np.zeros_like(X), where=soma != 0)
    termos = np.zeros_like(P)
    m = P > 0  # convenção: 0 * ln(0) = 0
    termos[m] = P[m] * np.log(P[m])
    entropia = -(1 / np.log(n)) * termos.sum(axis=0)
    diversidade = np.clip(1 - entropia, 0, None)
    if np.isclose(diversidade.sum(), 0):
        raise ValueError('A Entropia não conseguiu diferenciar os critérios.')
    return diversidade / diversidade.sum(), entropia, diversidade


def normalizar_topsis(X, tipo='vetorial'):
    if tipo == 'vetorial':
        den = np.sqrt((X ** 2).sum(axis=0))
        return np.divide(X, den, out=np.zeros_like(X), where=den != 0)
    if tipo == 'minmax':
        minimo, maximo = X.min(axis=0), X.max(axis=0)
        amp = maximo - minimo
        return np.divide(X - minimo, amp, out=np.zeros_like(X), where=amp != 0)
    raise ValueError("Use normalização 'vetorial' ou 'minmax'.")


def topsis(X, pesos, normalizacao='vetorial'):
    V = normalizar_topsis(X, normalizacao) * pesos
    ideal, anti = V.max(axis=0), V.min(axis=0)
    d_ideal = np.sqrt(((V - ideal) ** 2).sum(axis=1))
    d_anti = np.sqrt(((V - anti) ** 2).sum(axis=1))
    den = d_ideal + d_anti
    return np.divide(d_anti, den, out=np.full_like(den, 0.5), where=den != 0)


def waspas(X, pesos, lamb=0.5):
    if not 0 <= lamb <= 1:
        raise ValueError('Lambda deve estar entre 0 e 1.')
    maximos = X.max(axis=0)
    R = np.divide(X, maximos, out=np.ones_like(X), where=maximos != 0)
    wsm = (R * pesos).sum(axis=1)
    wpm = np.prod(np.power(R, pesos), axis=1)
    return lamb * wsm + (1 - lamb) * wpm


def marcos(X, pesos):
    ideal, anti = X.max(axis=0), X.min(axis=0)
    N = np.divide(X, ideal, out=np.ones_like(X), where=ideal != 0)
    N_anti = np.divide(anti, ideal, out=np.ones_like(ideal), where=ideal != 0)
    S = (N * pesos).sum(axis=1)
    S_anti, S_ideal = (N_anti * pesos).sum(), pesos.sum()
    if np.isclose(S_anti, 0):
        raise ValueError(
            'Soma ponderada da referência anti-ideal igual a zero.')
    Kmenos, Kmais = S / S_anti, S / S_ideal
    soma = Kmais + Kmenos
    fmais, fmenos = Kmenos / soma, Kmais / soma
    den = 1 + (1 - fmais) / fmais + (1 - fmenos) / fmenos
    return (Kmais + Kmenos) / den


def posicoes(scores):
    return pd.Series(scores).rank(ascending=False, method='average').to_numpy()


def spearman(a, b):
    return pd.Series(a).corr(pd.Series(b), method='spearman')


def executar_metodos(X, pesos, lamb=0.5):
    scores = {
        'TOPSIS': topsis(X, pesos, 'vetorial'),
        'WASPAS': waspas(X, pesos, lamb)
    }
    try:
        scores['MARCOS'] = marcos(X, pesos)
    except ValueError as erro:
        print(f'Aviso: MARCOS não calculado: {erro}')
    resultado = {}
    for metodo, valores in scores.items():
        resultado[metodo] = valores
        resultado[f'Posicao_{metodo}'] = posicoes(valores)
    return resultado


def analise_sensibilidade(X, pesos_ent, lamb=0.5):
    pesos_iguais = np.ones(X.shape[1]) / X.shape[1]
    cenarios = {
        'Entropia_TOPSIS_vetorial': topsis(X, pesos_ent, 'vetorial'),
        'Pesos_iguais_TOPSIS_vetorial': topsis(X, pesos_iguais, 'vetorial'),
        'Entropia_TOPSIS_minmax': topsis(X, pesos_ent, 'minmax'),
        'Entropia_WASPAS': waspas(X, pesos_ent, lamb)
    }
    try:
        cenarios['Entropia_MARCOS'] = marcos(X, pesos_ent)
    except ValueError as erro:
        print(f'Aviso: MARCOS omitido da sensibilidade: {erro}')
    base = posicoes(cenarios['Entropia_TOPSIS_vetorial'])
    n_top = min(10, len(base))
    top_base = set(np.where(base <= n_top)[0])
    linhas = []
    for nome, scores in cenarios.items():
        pos = posicoes(scores)
        top_atual = set(np.where(pos <= n_top)[0])
        linhas.append({
            'Cenario': nome,
            'Correlacao_Spearman_com_referencia': spearman(base, pos),
            'Sobreposicao_top_10_com_referencia': len(top_base & top_atual)
        })
    return pd.DataFrame(linhas), cenarios


def executar(caminho_csv, pasta_saida='resultados_mcdm', usar_c1=True, lamb=0.5):
    pasta = Path(pasta_saida)
    pasta.mkdir(parents=True, exist_ok=True)
    df, X, criterios, removidos = carregar_matriz(caminho_csv, usar_c1)
    print(f'Alternativas: {X.shape[0]}')
    print('Critérios:', criterios)
    if removidos:
        print('Critérios constantes removidos:', removidos)
    pesos, entropias, diversidades = pesos_entropia(X)
    tabela_pesos = pd.DataFrame({
        'Criterio': criterios, 'Entropia': entropias,
        'Diversidade': diversidades, 'Peso_Entropia': pesos
    })
    tabela_pesos.to_csv(pasta / 'pesos_entropia.csv',
                        index=False, encoding='utf-8-sig')
    print('\nPesos por Entropia:')
    print(tabela_pesos.to_string(index=False))

    calculos = executar_metodos(X, pesos, lamb)
    resultado = df.copy()
    for nome, valores in calculos.items():
        resultado[nome] = valores
    resultado.to_csv(pasta / 'ranking_comparativo.csv',
                     index=False, encoding='utf-8-sig')

    sens, cenarios = analise_sensibilidade(X, pesos, lamb)
    sens.to_csv(pasta / 'analise_sensibilidade.csv',
                index=False, encoding='utf-8-sig')
    por_cve = pd.DataFrame(
        {'CVE': df['CVE']}) if 'CVE' in df.columns else pd.DataFrame(index=df.index)
    for nome, scores in cenarios.items():
        por_cve[f'Score_{nome}'] = scores
        por_cve[f'Posicao_{nome}'] = posicoes(scores)
    por_cve.to_csv(pasta / 'rankings_sensibilidade_por_cve.csv',
                   index=False, encoding='utf-8-sig')

    print('\nAnálise de sensibilidade:')
    print(sens.to_string(index=False))
    print('\nArquivos gerados em:', pasta.resolve())
    return resultado, tabela_pesos, sens


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Entropia + TOPSIS/WASPAS/MARCOS + sensibilidade para CVEs do NVD.')
    parser.add_argument('csv', help='CSV gerado pelo conversor do NVD')
    parser.add_argument('-o', '--saida', default='resultados_mcdm')
    parser.add_argument('--sem-c1', action='store_true',
                        help='Executa análise sem C1 (gravidade)')
    parser.add_argument('--lambda-waspas', type=float, default=0.5)
    args = parser.parse_args()
    executar(args.csv, args.saida, not args.sem_c1, args.lambda_waspas)
