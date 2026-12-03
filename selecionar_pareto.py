#!/usr/bin/env python3
"""
Seleciona CVEs pelo princípio de Pareto (80/20), por ano e por método MCDM.

Estrutura esperada:
MCDM_vulnerabilidades/
  resultados_mcdm/
    2020/ranking_comparativo.csv
    2021/ranking_comparativo.csv
    ...

Uso:
  python selecionar_pareto.py
  python selecionar_pareto.py --limite 0.80
  python selecionar_pareto.py --entrada resultados_mcdm --saida resultados_pareto

Para cada ano e método, o script:
1. Ordena os CVEs pela pontuação (maior para menor).
2. Calcula a participação acumulada na soma das pontuações.
3. Seleciona até atingir o limite definido.
4. Inclui todos os CVEs empatados na pontuação do último selecionado.
5. Gera arquivos detalhados e um resumo geral.

Observação:
A aplicação pressupõe pontuações não negativas. O limite de 80% é aplicado
separadamente a cada método e ano, pois as escalas/distribuições podem variar.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd


METODOS = ("TOPSIS", "WASPAS", "MARCOS")
ARQUIVO_RANKING = "ranking_comparativo.csv"


def normalizar_nome(nome: object) -> str:
    """Normaliza um nome de coluna para facilitar a identificação."""
    return re.sub(r"[^a-z0-9]", "", str(nome).lower())


def localizar_coluna_cve(df: pd.DataFrame) -> str:
    """Localiza a coluna que identifica cada vulnerabilidade."""
    candidatas = []
    for coluna in df.columns:
        nome = normalizar_nome(coluna)
        if nome in {"cve", "cveid", "idcve", "vulnerabilityid"}:
            return coluna
        if "cve" in nome:
            candidatas.append(coluna)

    if candidatas:
        return candidatas[0]

    raise ValueError(
        "Não foi possível identificar a coluna de identificação dos CVEs. "
        f"Colunas encontradas: {list(df.columns)}"
    )


def localizar_coluna_pontuacao(df: pd.DataFrame, metodo: str) -> str:
    """
    Localiza a coluna de pontuação do método.
    Evita selecionar colunas de posição/ranking.
    """
    candidatas = []

    for coluna in df.columns:
        nome = normalizar_nome(coluna)
        if metodo.lower() not in nome:
            continue
        if any(palavra in nome for palavra in ("rank", "posicao", "posição", "ordem")):
            continue
        candidatas.append(coluna)

    if not candidatas:
        raise ValueError(
            f"Não encontrei uma coluna de pontuação para {metodo}. "
            f"Colunas disponíveis: {list(df.columns)}"
        )

    # Prioriza o nome exato do método; depois, nomes com "score" ou "pontuacao".
    for coluna in candidatas:
        if normalizar_nome(coluna) == metodo.lower():
            return coluna

    for coluna in candidatas:
        nome = normalizar_nome(coluna)
        if "score" in nome or "pontuacao" in nome:
            return coluna

    if len(candidatas) == 1:
        return candidatas[0]

    raise ValueError(
        f"Há mais de uma coluna possível para {metodo}: {candidatas}. "
        "Renomeie a coluna de pontuação ou ajuste localizar_coluna_pontuacao()."
    )


def selecionar_pareto(
    df: pd.DataFrame,
    coluna_cve: str,
    coluna_score: str,
    limite: float,
) -> tuple[pd.DataFrame, dict]:
    """Calcula a seleção Pareto de um método para um ano."""
    trabalho = df.copy()
    trabalho[coluna_score] = pd.to_numeric(
        trabalho[coluna_score], errors="coerce"
    )
    trabalho = trabalho.dropna(subset=[coluna_cve, coluna_score])

    if trabalho.empty:
        raise ValueError(f"A coluna {coluna_score} não possui dados válidos.")

    if (trabalho[coluna_score] < 0).any():
        raise ValueError(
            f"A coluna {coluna_score} contém pontuações negativas. "
            "A participação acumulada de Pareto exige valores não negativos."
        )

    total = trabalho[coluna_score].sum()
    if total <= 0:
        raise ValueError(
            f"A soma das pontuações de {coluna_score} é zero ou negativa."
        )

    # Ordenação estável: mantém a ordem original quando houver empate.
    trabalho = trabalho.sort_values(
        by=coluna_score, ascending=False, kind="mergesort"
    ).reset_index(drop=True)

    trabalho["posicao_pareto"] = range(1, len(trabalho) + 1)
    trabalho["participacao_pontuacao"] = trabalho[coluna_score] / total
    trabalho["participacao_acumulada"] = (
        trabalho["participacao_pontuacao"].cumsum()
    )

    # Primeiro registro que alcança ou ultrapassa o limite.
    indice_corte = trabalho["participacao_acumulada"].ge(limite).idxmax()
    pontuacao_corte = trabalho.loc[indice_corte, coluna_score]

    # Inclui todos os empates na pontuação de corte.
    trabalho["selecionado_pareto"] = (
        trabalho[coluna_score] >= pontuacao_corte
    )

    selecionados = trabalho["selecionado_pareto"]
    quantidade = int(selecionados.sum())
    participacao_real = float(
        trabalho.loc[selecionados, coluna_score].sum() / total
    )

    resumo = {
        "quantidade_cves_total": int(len(trabalho)),
        "quantidade_cves_selecionados": quantidade,
        "percentual_cves_selecionados": quantidade / len(trabalho),
        "limite_pareto": limite,
        "participacao_pontuacao_selecionados": participacao_real,
        "pontuacao_corte": float(pontuacao_corte),
        "pontuacao_total": float(total),
    }

    return trabalho, resumo


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Seleciona CVEs pelo princípio de Pareto por ano e método."
    )
    parser.add_argument(
        "--entrada",
        default="resultados_mcdm",
        help="Pasta que contém as subpastas de cada ano (padrão: resultados_mcdm).",
    )
    parser.add_argument(
        "--saida",
        default="resultados_pareto",
        help="Pasta de saída (padrão: resultados_pareto).",
    )
    parser.add_argument(
        "--limite",
        type=float,
        default=0.80,
        help="Participação acumulada desejada, entre 0 e 1 (padrão: 0.80).",
    )
    parser.add_argument(
        "--arquivo",
        default=ARQUIVO_RANKING,
        help=f"Nome do CSV de entrada (padrão: {ARQUIVO_RANKING}).",
    )
    args = parser.parse_args()

    if not 0 < args.limite <= 1:
        parser.error("--limite deve ser maior que 0 e menor ou igual a 1.")

    pasta_entrada = Path(args.entrada)
    pasta_saida = Path(args.saida)

    if not pasta_entrada.exists():
        print(f"ERRO: pasta de entrada não encontrada: {pasta_entrada}")
        return 1

    arquivos = sorted(pasta_entrada.glob(f"*/{args.arquivo}"))
    if not arquivos:
        print(
            f"ERRO: não encontrei '{args.arquivo}' em subpastas de "
            f"{pasta_entrada.resolve()}"
        )
        return 1

    resumos = []
    erros = []

    for caminho_csv in arquivos:
        ano = caminho_csv.parent.name
        print(f"\nProcessando ano {ano}...")

        try:
            df = pd.read_csv(caminho_csv)
            coluna_cve = localizar_coluna_cve(df)
        except Exception as erro:
            erros.append((ano, str(erro)))
            print(f"  ERRO ao ler arquivo: {erro}")
            continue

        pasta_ano_saida = pasta_saida / ano
        pasta_ano_saida.mkdir(parents=True, exist_ok=True)

        for metodo in METODOS:
            try:
                coluna_score = localizar_coluna_pontuacao(df, metodo)
                resultado, resumo = selecionar_pareto(
                    df, coluna_cve, coluna_score, args.limite
                )

                resumo.update({"ano": ano, "metodo": metodo})
                resumos.append(resumo)

                # Arquivo completo: contém selecionados e não selecionados.
                caminho_detalhado = pasta_ano_saida / f"pareto_{metodo.lower()}.csv"
                resultado.to_csv(
                    caminho_detalhado, index=False, encoding="utf-8-sig"
                )

                # Arquivo apenas com os CVEs selecionados.
                caminho_selecionados = (
                    pasta_ano_saida / f"cves_selecionados_{metodo.lower()}.csv"
                )
                resultado.loc[resultado["selecionado_pareto"]].to_csv(
                    caminho_selecionados, index=False, encoding="utf-8-sig"
                )

                print(
                    f"  {metodo}: {resumo['quantidade_cves_selecionados']} "
                    f"de {resumo['quantidade_cves_total']} CVEs selecionados "
                    f"({resumo['percentual_cves_selecionados']:.2%} das alternativas); "
                    f"participação na pontuação = "
                    f"{resumo['participacao_pontuacao_selecionados']:.2%}"
                )
            except Exception as erro:
                erros.append((f"{ano}/{metodo}", str(erro)))
                print(f"  ERRO em {metodo}: {erro}")

    if resumos:
        pasta_saida.mkdir(parents=True, exist_ok=True)
        resumo_df = pd.DataFrame(resumos)
        colunas = [
            "ano",
            "metodo",
            "quantidade_cves_total",
            "quantidade_cves_selecionados",
            "percentual_cves_selecionados",
            "limite_pareto",
            "participacao_pontuacao_selecionados",
            "pontuacao_corte",
            "pontuacao_total",
        ]
        resumo_df = resumo_df[colunas].sort_values(["ano", "metodo"])
        resumo_df.to_csv(
            pasta_saida / "resumo_pareto_por_ano.csv",
            index=False,
            encoding="utf-8-sig",
        )

    print("\nConcluído.")
    print(f"Resultados salvos em: {pasta_saida.resolve()}")

    if erros:
        print("\nOcorreram problemas:")
        for local, erro in erros:
            print(f"  - {local}: {erro}")
        return 2

    return 0


if __name__ == "__main__":
    sys.exit(main())
