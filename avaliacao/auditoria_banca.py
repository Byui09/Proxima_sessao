import numpy as np
import pandas as pd


def validar_ids_inteiros(coluna: pd.Series, nome: str) -> pd.Series:
    valores = pd.to_numeric(coluna, errors="coerce")
    if valores.isna().any() or not np.isfinite(valores).all():
        raise ValueError(f"A coluna '{nome}' contém valores inválidos ou nulos.")
    if not (valores % 1 == 0).all():
        raise ValueError(f"A coluna '{nome}' deve conter apenas números inteiros.")
    return valores.astype(int)


def parse_booleano(valor) -> bool:
    if isinstance(valor, (bool, np.bool_)):
        return bool(valor)
    if isinstance(valor, (int, float, np.number)) and not pd.isna(valor):
        if valor in (1, 0):
            return bool(valor)
    texto = str(valor).strip().lower()
    if texto in ("true", "1", "sim", "yes"):
        return True
    if texto in ("false", "0", "nao", "não", "no"):
        return False
    raise ValueError(f"Valor booleano inválido em 'is_low_history': {valor!r}")


def calcular_metricas_usuario(
    recomendados: list[int], relevantes: set[int], k: int = 10
) -> tuple[float, float, float, float]:
    if not relevantes:
        return 0.0, 0.0, 0.0, 0.0

    recomendados = recomendados[:k]
    hits = [1 if fid in relevantes else 0 for fid in recomendados]
    acertos_total = sum(hits)

    hit_rate = 1.0 if acertos_total > 0 else 0.0
    recall = acertos_total / len(relevantes)

    dcg = sum(rel / np.log2(idx + 2) for idx, rel in enumerate(hits))
    idcg = sum(1.0 / np.log2(idx + 2) for idx in range(min(len(relevantes), k)))
    ndcg = dcg / idcg if idcg > 0 else 0.0

    score_ap, acertos = 0.0, 0
    for idx, rel in enumerate(hits):
        if rel:
            acertos += 1
            score_ap += acertos / (idx + 1)
    ap = score_ap / min(len(relevantes), k)

    return ndcg, hit_rate, ap, recall


def calcular_diversidade_intra_lista(recomendados: list[int], generos_por_filme: dict[int, set[str]]) -> float:
    """Distância média de Jaccard entre todos os pares de filmes recomendados na lista (0 = idênticos, 1 = disjuntos)."""
    n = len(recomendados)
    if n < 2:
        return 0.0
    distancias = []
    for i in range(n):
        g_i = generos_por_filme.get(recomendados[i], set())
        for j in range(i + 1, n):
            g_j = generos_por_filme.get(recomendados[j], set())
            uniao = len(g_i | g_j)
            jaccard = (len(g_i & g_j) / uniao) if uniao > 0 else 0.0
            distancias.append(1.0 - jaccard)
    return float(np.mean(distancias))


def diagnosticar_gabarito(caminho_gabarito: str = "gabarito_privado.csv") -> None:
    gab = pd.read_csv(caminho_gabarito)
    gab["usuario_id"] = validar_ids_inteiros(gab["usuario_id"], "gabarito.usuario_id")
    if gab["usuario_id"].duplicated().any():
        raise ValueError("O gabarito contém usuários duplicados.")

    tamanhos = gab["filmes_relevantes"].apply(lambda s: len(str(s).strip().split()))
    faixas = pd.cut(
        tamanhos,
        bins=[0, 2, 4, 6, np.inf],
        labels=["1-2 filmes", "3-4 filmes", "5-6 filmes", "7 ou mais"],
    )
    dist = faixas.value_counts().sort_index()

    print("\n=== DIAGNÓSTICO DO GABARITO (DISTRIBUIÇÃO DE RELEVÂNCIA) ===")
    print(f"- Total de usuários no teste: {len(tamanhos)}")
    print(
        f"- Média de filmes relevantes/usuário: {tamanhos.mean():.2f} "
        f"(Mediana: {tamanhos.median():.1f} | Máx: {tamanhos.max()})"
    )
    for faixa, qtd in dist.items():
        print(f"  {faixa:<12}: {qtd:3d} usuários ({qtd/len(tamanhos)*100:.1f}%)")


def auditar_submissao(
    caminho_submissao: str,
    nome_modelo: str,
    caminho_gabarito: str = "gabarito_privado.csv",
    caminho_auditoria: str = "auditoria_privada.csv",
    caminho_treino: str = "treino_avaliacoes.csv",
    caminho_catalogo: str = "filmes_metadados.csv",
    k: int = 10,
) -> dict:
    # 0. Validar parâmetro K
    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)) or k <= 0:
        raise ValueError("K deve ser um inteiro positivo.")
    k = int(k)

    # 1. Ler e validar IDs/duplicatas de todos os arquivos
    sub = pd.read_csv(caminho_submissao)
    gab = pd.read_csv(caminho_gabarito)
    aud = pd.read_csv(caminho_auditoria)
    treino = pd.read_csv(caminho_treino)
    catalogo = pd.read_csv(caminho_catalogo)

    catalogo["filme_id"] = validar_ids_inteiros(catalogo["filme_id"], "catalogo.filme_id")
    if catalogo["filme_id"].duplicated().any():
        raise ValueError("O catálogo contém filmes duplicados.")
    todos_filmes = set(catalogo["filme_id"])

    treino["usuario_id"] = validar_ids_inteiros(treino["usuario_id"], "treino.usuario_id")
    treino["filme_id"] = validar_ids_inteiros(treino["filme_id"], "treino.filme_id")
    vistos_map = treino.groupby("usuario_id")["filme_id"].apply(set).to_dict()

    for df_ref, nome_ref in [(gab, "gabarito"), (aud, "auditoria"), (sub, f"submissao ({nome_modelo})")]:
        df_ref["usuario_id"] = validar_ids_inteiros(df_ref["usuario_id"], f"{nome_ref}.usuario_id")
        if df_ref["usuario_id"].duplicated().any():
            raise ValueError(f"[{nome_modelo}] Existem usuários duplicados em '{nome_ref}'.")

    # 2. Definir Populares (Head: Top 20% por volume de avaliações no treino) vs. Cauda Longa (80% restantes)
    # Nota: Em caso de empate exato na fronteira dos 20%, o desempate segue a ordem crescente de filme_id.
    contagem_filmes = (
        treino["filme_id"]
        .value_counts()
        .reindex(sorted(todos_filmes), fill_value=0)
        .reset_index()
    )
    contagem_filmes.columns = ["filme_id", "qtd"]
    contagem_filmes = contagem_filmes.sort_values(["qtd", "filme_id"], ascending=[False, True])
    n_head = max(1, int(len(todos_filmes) * 0.20))
    filmes_populares = set(contagem_filmes.head(n_head)["filme_id"])
    filmes_cauda_longa = todos_filmes - filmes_populares

    generos_por_filme = {}
    if "generos" in catalogo.columns:
        for _, row in catalogo.iterrows():
            fid = int(row["filme_id"])
            gens = {g.strip() for g in str(row["generos"]).split(",") if g.strip() and str(row["generos"]) != "nan"}
            generos_por_filme[fid] = gens

    # 3. Mapear e validar alinhamento entre submissão, gabarito e auditoria privada
    gab_map = {
        int(row["usuario_id"]): {int(x) for x in str(row["filmes_relevantes"]).strip().split()}
        for _, row in gab.iterrows()
    }
    low_hist_map = {
        int(row["usuario_id"]): parse_booleano(row["is_low_history"])
        for _, row in aud.iterrows()
    }

    if set(low_hist_map.keys()) != set(gab_map.keys()):
        raise ValueError(f"[{nome_modelo}] Usuários de 'auditoria_privada.csv' diferem do gabarito.")

    preds_map = {}
    for _, row in sub.iterrows():
        uid = int(row["usuario_id"])
        tokens = str(row["filmes_recomendados"]).strip().split()
        try:
            recs = [int(x) for x in tokens]
        except ValueError:
            raise ValueError(f"[{nome_modelo}] Usuário {uid}: IDs recomendados devem ser inteiros.")

        if len(recs) != k:
            raise ValueError(f"[{nome_modelo}] Usuário {uid}: esperado {k} filmes, encontrado {len(recs)}.")
        if len(set(recs)) != k:
            raise ValueError(f"[{nome_modelo}] Usuário {uid}: contém filmes duplicados.")
        if not set(recs).issubset(todos_filmes):
            raise ValueError(f"[{nome_modelo}] Usuário {uid}: recomendou filme fora do catálogo.")
        if set(recs).intersection(vistos_map.get(uid, set())):
            raise ValueError(f"[{nome_modelo}] Usuário {uid}: recomendou filme já avaliado no treino.")

        preds_map[uid] = recs

    if set(preds_map.keys()) != set(gab_map.keys()):
        raise ValueError(f"[{nome_modelo}] Usuários da submissão diferem do gabarito.")

    # 4. Acumuladores por segmento
    metricas_globais = []
    metricas_low = []
    metricas_high = []
    metricas_head_hits = []
    metricas_longtail_hits = []
    prop_longtail_rec = []
    recuperacao_integral = []
    diversidade_ild = []
    itens_unicos_recomendados = set()

    for uid, relevantes in gab_map.items():
        recs = preds_map[uid]
        itens_unicos_recomendados.update(recs)

        # Global
        ndcg, hr, ap, rec_u = calcular_metricas_usuario(recs, relevantes, k)
        metricas_globais.append((ndcg, hr, ap, rec_u))

        # Taxa de Recuperação Integral do Gabarito (100% dos relevantes recuperados no Top-K)
        recuperacao_integral.append(1.0 if relevantes.issubset(set(recs)) else 0.0)

        # Diversidade Intra-Lista (ILD de gêneros)
        if generos_por_filme:
            diversidade_ild.append(calcular_diversidade_intra_lista(recs, generos_por_filme))

        # Low-History vs. Histórico Maior
        if low_hist_map[uid]:
            metricas_low.append((ndcg, hr, ap, rec_u))
        else:
            metricas_high.append((ndcg, hr, ap, rec_u))

        # Exposição de Cauda Longa (% das K recomendações fora do Top 20% mais avaliado no treino)
        qtd_lt = sum(1 for fid in recs if fid in filmes_cauda_longa)
        prop_longtail_rec.append(qtd_lt / k)

        # Recuperação restrita a itens Populares vs. Cauda Longa (para usuários com relevância no respectivo grupo)
        rel_head = relevantes.intersection(filmes_populares)
        if rel_head:
            metricas_head_hits.append(calcular_metricas_usuario(recs, rel_head, k))

        rel_lt = relevantes.intersection(filmes_cauda_longa)
        if rel_lt:
            metricas_longtail_hits.append(calcular_metricas_usuario(recs, rel_lt, k))

    def resumir(lista):
        if not lista:
            return 0.0, 0.0, 0.0, 0.0, 0
        arr = np.array(lista)
        return (
            float(arr[:, 0].mean()),
            float(arr[:, 1].mean()),
            float(arr[:, 2].mean()),
            float(arr[:, 3].mean()),
            len(lista),
        )

    g_ndcg, g_hr, g_map, g_rec, n_global = resumir(metricas_globais)
    l_ndcg, _, _, _, n_low = resumir(metricas_low)
    h_ndcg, _, _, _, n_high = resumir(metricas_high)
    pop_ndcg, _, _, _, n_pop = resumir(metricas_head_hits)
    lt_ndcg, lt_hr, _, _, n_lt = resumir(metricas_longtail_hits)
    cobertura_catalogo = len(itens_unicos_recomendados) / len(todos_filmes) * 100

    resultado = {
        "Modelo": nome_modelo,
        f"NDCG@{k} (N={n_global})": f"{g_ndcg:.4f}",
        f"HitRate@{k}": f"{g_hr*100:.2f}%",
        f"MAP@{k}": f"{g_map:.4f}",
        f"Recall@{k}": f"{g_rec*100:.2f}%",
        "Recup. Integral Gabarito": f"{np.mean(recuperacao_integral)*100:.2f}%",
        f"NDCG Low-Hist (N={n_low})": f"{l_ndcg:.4f}",
        f"NDCG High-Hist (N={n_high})": f"{h_ndcg:.4f}",
        f"NDCG Populares (N={n_pop})": f"{pop_ndcg:.4f}",
        f"NDCG Cauda Longa (N={n_lt})": f"{lt_ndcg:.4f}",
        "HitRate Cauda Longa": f"{lt_hr*100:.2f}%",
        "% Recs Cauda Longa": f"{np.mean(prop_longtail_rec)*100:.1f}%",
        "Cobertura Catálogo": f"{cobertura_catalogo:.1f}%",
    }
    if diversidade_ild:
        resultado["Diversidade ILD (Gêneros)"] = f"{np.mean(diversidade_ild):.3f}"

    return resultado


if __name__ == "__main__":
    diagnosticar_gabarito("gabarito_privado.csv")

    modelos_para_auditar = [
        ("Baseline (Popularidade)", "submissao_baseline.csv"),
        ("TruncatedSVD (Intended)", "submissao_intended.csv"),
        ("EASE^R Híbrido (Top)", "submissao_ease_hibrido.csv"),
    ]

    relatorio = []
    for nome, arquivo in modelos_para_auditar:
        try:
            relatorio.append(auditar_submissao(arquivo, nome))
        except FileNotFoundError:
            print(f"[Aviso] Arquivo '{arquivo}' não encontrado; pulando.")

    if relatorio:
        df_relatorio = pd.DataFrame(relatorio)
        print("\n=== AUDITORIA DA BANCA POR SEGMENTO (USUÁRIOS E POPULARIDADE) ===\n")
        print(df_relatorio.to_string(index=False))
        df_relatorio.to_csv("relatorio_auditoria_modelos.csv", index=False)
        print("\nTabela salva em 'relatorio_auditoria_modelos.csv'.")