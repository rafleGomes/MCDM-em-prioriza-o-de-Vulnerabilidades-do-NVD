#!/usr/bin/env python3
"""
Converte arquivos JSON do NVD 2.0 para CSV, extraindo métricas CVSS 3.1.

Uso:
    python extrair_nvd.py caminho/arquivo.json
    python extrair_nvd.py caminho/arquivo.json -o saida.csv
    python extrair_nvd.py caminho/arquivo.zip
"""

import argparse
import json
import zipfile
from pathlib import Path

import pandas as pd


# Conversão dos impactos categóricos para valores numéricos.
MAPA_IMPACTO = {
    "NONE": 0,
    "LOW": 1,
    "HIGH": 2,
}


def carregar_json(caminho):
    """Carrega um JSON do NVD. Também aceita um ZIP contendo um JSON."""
    caminho = Path(caminho)

    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")

    if caminho.suffix.lower() == ".zip":
        with zipfile.ZipFile(caminho, "r") as arquivo_zip:
            jsons = [
                nome for nome in arquivo_zip.namelist()
                if nome.lower().endswith(".json") and not nome.endswith("/")
            ]

            if not jsons:
                raise ValueError("O ZIP não contém nenhum arquivo .json.")

            # Prioriza um arquivo cujo nome indique a base CVE do NVD.
            jsons.sort(key=lambda nome: (
                "nvdcve" not in Path(nome).name.lower(), nome))
            nome_json = jsons[0]

            with arquivo_zip.open(nome_json) as arquivo:
                return json.load(arquivo)

    if caminho.suffix.lower() != ".json":
        raise ValueError(
            "Formato não suportado. Envie um arquivo .json ou .zip.")

    with caminho.open("r", encoding="utf-8") as arquivo:
        return json.load(arquivo)


def escolher_cvss31(metricas):
    """
    Seleciona a métrica CVSS 3.1.
    Dá preferência à métrica Primary; se não existir, usa a primeira disponível.
    """
    lista = metricas.get("cvssMetricV31", [])

    if not lista:
        return None

    for metrica in lista:
        if metrica.get("type", "").lower() == "primary":
            return metrica

    return lista[0]


def extrair_descricao(cve):
    """Prioriza português do Brasil e utiliza inglês como alternativa."""
    descricoes = cve.get("descriptions", [])

    for idioma in ("pt-BR", "pt", "en"):
        for descricao in descricoes:
            if descricao.get("lang", "").lower() == idioma.lower():
                return descricao.get("value", "")

    return "Descrição não disponível"


def extrair_produtos(cve):
    """Extrai os identificadores CPE encontrados nas configurações do CVE."""
    produtos = set()

    def percorrer(objeto):
        if isinstance(objeto, dict):
            for correspondencia in objeto.get("cpeMatch", []):
                criterio = correspondencia.get("criteria")
                if criterio:
                    produtos.add(criterio)

            for valor in objeto.values():
                if isinstance(valor, (dict, list)):
                    percorrer(valor)

        elif isinstance(objeto, list):
            for item in objeto:
                percorrer(item)

    percorrer(cve.get("configurations", []))
    return "; ".join(sorted(produtos)) if produtos else "Não informado"


def extrair_registro(item):
    """Transforma um registro individual do NVD em um dicionário para o CSV."""
    cve = item.get("cve", {})
    metricas = cve.get("metrics", {})
    metrica = escolher_cvss31(metricas)

    # Registros sem CVSS 3.1 não entram na matriz desta versão do estudo.
    if metrica is None:
        return None

    dados_cvss = metrica.get("cvssData", {})

    confidencialidade = dados_cvss.get("confidentialityImpact", "")
    integridade = dados_cvss.get("integrityImpact", "")
    disponibilidade = dados_cvss.get("availabilityImpact", "")

    return {
        "CVE": cve.get("id", ""),
        "Produto_afetado": extrair_produtos(cve),
        "Data_publicacao": cve.get("published", ""),
        "C1_Gravidade": dados_cvss.get("baseScore"),
        "C2_Facilidade_exploracao": metrica.get("exploitabilityScore"),
        "C3_Confidencialidade": MAPA_IMPACTO.get(confidencialidade),
        "C4_Integridade": MAPA_IMPACTO.get(integridade),
        "C5_Disponibilidade": MAPA_IMPACTO.get(disponibilidade),
        "Severidade_CVSS": dados_cvss.get("baseSeverity", ""),
        "Confidencialidade_original": confidencialidade,
        "Integridade_original": integridade,
        "Disponibilidade_original": disponibilidade,
        "Vetor_ataque": dados_cvss.get("attackVector", ""),
        "Complexidade_ataque": dados_cvss.get("attackComplexity", ""),
        "Privilegios_necessarios": dados_cvss.get("privilegesRequired", ""),
        "Interacao_usuario": dados_cvss.get("userInteraction", ""),
        "Tipo_metrica": metrica.get("type", ""),
        "Fonte_metrica": metrica.get("source", ""),
        "Descricao": extrair_descricao(cve),
    }


def converter_json_para_csv(entrada, saida=None):
    """Converte o arquivo NVD para CSV e retorna o DataFrame gerado."""
    dados = carregar_json(entrada)
    vulnerabilidades = dados.get("vulnerabilities", [])

    registros = []
    sem_cvss31 = 0

    for item in vulnerabilidades:
        registro = extrair_registro(item)

        if registro is None:
            sem_cvss31 += 1
        else:
            registros.append(registro)

    if not registros:
        raise ValueError(
            "Nenhum CVE com métricas CVSS 3.1 foi encontrado no arquivo."
        )

    df = pd.DataFrame(registros)

    if saida is None:
        caminho_entrada = Path(entrada)
        saida = caminho_entrada.with_suffix(".csv")
    else:
        saida = Path(saida)

    saida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(saida, index=False, encoding="utf-8-sig")

    print("\nConversão concluída!")
    print(f"Registros encontrados no JSON: {len(vulnerabilidades)}")
    print(f"CVE com CVSS 3.1 exportados: {len(df)}")
    print(f"CVE sem CVSS 3.1 ignorados: {sem_cvss31}")
    print(f"Arquivo CSV salvo em: {saida.resolve()}")

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Converte JSON/ZIP do NVD 2.0 para CSV com métricas CVSS 3.1."
    )
    parser.add_argument(
        "entrada",
        help="Caminho do arquivo JSON ou ZIP do NVD."
    )
    parser.add_argument(
        "-o", "--saida",
        help="Caminho e nome do CSV de saída (opcional)."
    )

    argumentos = parser.parse_args()

    df = converter_json_para_csv(argumentos.entrada, argumentos.saida)

    print("\nPrévia dos dados:")
    print(df[["CVE", "C1_Gravidade", "C2_Facilidade_exploracao",
              "C3_Confidencialidade", "C4_Integridade",
              "C5_Disponibilidade"]].head().to_string(index=False))


if __name__ == "__main__":
    main()
