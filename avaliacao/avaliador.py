import os

import numpy as np
import pandas as pd


def resolver_caminho(nome_arquivo: str, subpasta_padrao: str) -> str:
    """Localiza o arquivo na pasta atual, na subpasta do repositório ou um nível acima."""
    candidatos = [
        nome_arquivo,
        os.path.join(subpasta_padrao, nome_arquivo),
        os.path.join("..", subpasta_padrao, nome_arquivo),
    ]
    for caminho in candidatos:
        if os.path.exists(caminho):
            return caminho
    return nome_arquivo


def validar_ids_inteiros(coluna: pd.Series, nome: str) -> pd.Series:
    valores = pd.to_numeric(coluna, errors="coerce")
    if valores.isna().any() or not np.isfinite(valores).all():
        raise ValueError(f"A coluna '{nome}' contém valores inválidos ou nulos.")
    if not (valores % 1 == 0).all():
        raise ValueError(f"A coluna '{nome}' deve conter apenas números inteiros.")
    return valores.astype(int)


def validar_e_avaliar(
    caminho_submissao: str,
    caminho_gabarito: str | None = None,
    caminho_catalogo: str | None = None,
    caminho_treino: str | None = None,
    k: int = 10,
) -> dict:
    # 0. Validar parâmetro K
    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)) or k <= 0:
        raise ValueError("K deve ser um inteiro positivo.")
    k = int(k)

    caminho_gabarito = caminho_gabarito or resolver_caminho("gabarito_privado.csv", "avaliacao")
    caminho_catalogo = caminho_catalogo or resolver_caminho("filmes_metadados.csv", "dados_publicos")
    caminho_treino = caminho_treino or resolver_caminho("treino_avaliacoes.csv", "dados_publicos")

    # 1. Ler arquivos
    sub = pd.read_csv(caminho_submissao)
    gab = pd.read_csv(caminho_gabarito)
    catalogo = pd.read_csv(caminho_catalogo)
    treino = pd.read_csv(caminho_treino)

    # 2. Validar colunas obrigatórias de todos os arquivos
    esquemas = {
        "submissao": (sub, {"usuario_id", "filmes_recomendados"}),
        "gabarito": (gab, {"usuario_id", "filmes_relevantes"}),
        "catalogo": (catalogo, {"filme_id"}),
        "treino": (treino, {"usuario_id", "filme_id"}),
    }
    for nome_arq, (df, cols_esperadas) in esquemas.items():
        if not cols_esperadas.issubset(df.columns):
            raise ValueError(
                f"Arquivo '{nome_arq}' inválido. Esperado: {cols_esperadas}, encontrado: {set(df.columns)}"
            )

    # 3. Validar integridade dos arquivos de referência (catálogo, treino e gabarito)
    catalogo_ids = set(validar_ids_inteiros(catalogo["filme_id"], "catalogo.filme_id"))
    treino["usuario_id"] = validar_ids_inteiros(treino["usuario_id"], "treino.usuario_id")
    treino["filme_id"] = validar_ids_inteiros(treino["filme_id"], "treino.filme_id")

    gab["usuario_id"] = validar_ids_inteiros(gab["usuario_id"], "gabarito.usuario_id")
    if gab["usuario_id"].duplicated().any():
        raise ValueError("O gabarito contém usuários duplicados.")
    if gab["filmes_relevantes"].isna().any():
        raise ValueError("O gabarito contém listas de relevância vazias.")

    usuarios_treino = set(treino["usuario_id"])
    usuarios_esperados = set(gab["usuario_id"])
    if not usuarios_esperados.issubset(usuarios_treino):
        raise ValueError("Existem usuários no gabarito que não estão presentes no treino.")

    gabarito_relevantes = {}
    for _, row in gab.iterrows():
        uid = int(row["usuario_id"])
        tokens = str(row["filmes_relevantes"]).strip().split()
        if not tokens:
            raise ValueError(f"Gabarito — Usuário {uid}: não possui filmes relevantes.")
        try:
            rel_lista = [int(t) for t in tokens]
        except ValueError:
            raise ValueError(f"Gabarito — Usuário {uid}: IDs relevantes inválidos.")

        if len(set(rel_lista)) != len(rel_lista):
            raise ValueError(f"Gabarito — Usuário {uid}: contém filmes relevantes duplicados.")

        rel_set = set(rel_lista)
        if not rel_set.issubset(catalogo_ids):
            raise ValueError(f"Gabarito — Usuário {uid}: contém filmes fora do catálogo.")

        gabarito_relevantes[uid] = rel_set

    # 4. Validar IDs dos usuários na submissão
    sub["usuario_id"] = validar_ids_inteiros(sub["usuario_id"], "submissao.usuario_id")
    if sub["usuario_id"].duplicated().any():
        dups = sub[sub["usuario_id"].duplicated()]["usuario_id"].tolist()[:5]
        raise ValueError(f"Existem usuários duplicados na submissão (ex: {dups}).")

    usuarios_enviados = set(sub["usuario_id"])
    if usuarios_enviados != usuarios_esperados:
        faltantes = len(usuarios_esperados - usuarios_enviados)
        extras = len(usuarios_enviados - usuarios_esperados)
        raise ValueError(
            f"Conjunto de 'usuario_id' incorreto (faltantes: {faltantes}, extras: {extras})."
        )

    # 5. Validar estritamente as recomendações antes do cálculo das métricas
    if sub["filmes_recomendados"].isna().any():
        raise ValueError("Existem linhas vazias (NaN) em 'filmes_recomendados'.")

    vistos_treino = treino.groupby("usuario_id")["filme_id"].apply(set).to_dict()
    preds_validadas = {}

    for _, row in sub.iterrows():
        uid = int(row["usuario_id"])
        tokens = str(row["filmes_recomendados"]).strip().split()

        if len(tokens) != k:
            raise ValueError(
                f"Usuário {uid}: esperado exatamente {k} filmes, encontrado {len(tokens)}."
            )
        try:
            filmes = [int(t) for t in tokens]
        except ValueError:
            raise ValueError(
                f"Usuário {uid}: IDs devem ser números inteiros separados por espaço."
            )

        if len(set(filmes)) != k:
            raise ValueError(f"Usuário {uid}: contém filmes repetidos na recomendação.")

        invalidos = [f for f in filmes if f not in catalogo_ids]
        if invalidos:
            raise ValueError(
                f"Usuário {uid}: IDs fora do catálogo oficial: {invalidos}."
            )

        vistos = vistos_treino.get(uid, set())
        ja_vistos_rec = set(filmes).intersection(vistos)
        if ja_vistos_rec:
            raise ValueError(
                f"Usuário {uid}: recomendou filmes já avaliados no treino: {sorted(ja_vistos_rec)}."
            )

        preds_validadas[uid] = filmes

    # 6. Calcular métricas oficiais (NDCG@K, HitRate@K e MAP@K)
    ndcgs, hit_rates, maps = [], [], []

    for uid, relevantes in gabarito_relevantes.items():
        recomendados = preds_validadas[uid]
        hits = [1 if fid in relevantes else 0 for fid in recomendados]

        # HitRate@K
        hit_rates.append(1.0 if sum(hits) > 0 else 0.0)

        # NDCG@K
        dcg = sum(rel / np.log2(idx + 2) for idx, rel in enumerate(hits))
        idcg = sum(1.0 / np.log2(idx + 2) for idx in range(min(len(relevantes), k)))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

        # MAP@K
        score_ap, acertos = 0.0, 0
        for idx, rel in enumerate(hits):
            if rel:
                acertos += 1
                score_ap += acertos / (idx + 1)
        maps.append(score_ap / min(len(relevantes), k))

    resultados = {
        f"NDCG@{k}": round(float(np.mean(ndcgs)), 4),
        f"HitRate@{k}": round(float(np.mean(hit_rates)), 4),
        f"MAP@{k}": round(float(np.mean(maps)), 4),
    }

    print(f"=== Avaliação: {caminho_submissao} ===")
    for metrica, valor in resultados.items():
        print(f"  {metrica}: {valor:.4f}")
    print()

    return resultados


if __name__ == "__main__":
    arquivo_participante = resolver_caminho("submissao.csv", "notebooks")
    try:
        validar_e_avaliar(arquivo_participante)
    except FileNotFoundError as erro:
        print(f"[Erro] Arquivo '{erro.filename}' não encontrado.\n")