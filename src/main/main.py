# -*- coding: utf-8 -*-
"""
main.py -- Coleta real (Bluesky/Mastodon/Lemmy) + Jigsaw + BLOCO 4 completo
Execucao continua via terminal: python main.py
Sem IBM Quantum real -- so SBERT + Qiskit/Aer local.

Requisitos:
  pip install requests beautifulsoup4 pandas numpy scipy nltk datasets \
              sentence-transformers scikit-learn qiskit qiskit-aer

A coleta do Bluesky pede handle + App Password em tempo de execucao
(Bluesky > Settings > Privacy and Security > App Passwords). Nada e salvo
em texto claro no codigo.

pip install -r requirements.txt
"""

import os
import re
import time
import getpass
import requests
import numpy as np
import pandas as pd
import nltk
from bs4 import BeautifulSoup
from datasets import load_dataset
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from scipy.stats import spearmanr

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.quantum_info import Statevector
from qiskit.circuit.library import StatePreparation, ZZFeatureMap
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

os.makedirs("data/results", exist_ok=True)

# ============================================================================
# PARAMETROS GERAIS
# ============================================================================

N_TREINO = 1000              # Jigsaw, balanceado (500 risco / 500 seguro)
ALVO_BLUESKY = 600
ALVO_MASTODON = 600
ALVO_LEMMY = 600
K = 5
SEED = 42

# Bloco 4 -- matriz experimental COMPLETA (conforme pedido pelo orientador)
D_LIST = [4, 6, 8, 10, 12]
SHOTS_LIST = [256, 512, 1024, 4096]
N_REPETICOES_B4 = 10          # professor pediu >=10 seeds/runs
N_AMOSTRA_B4 = 10             # 5 risco + 5 seguro (mantem o custo tratavel c/ reps=10)
N_AMOSTRA_CONCORDANCIA = 150  # amostra por plataforma p/ concordancia com o classico
MAX_QUBITS_SWAP_TEST = 17     # acima disso, pula o ambiente ruidoso p/ essa combinacao
ERRO_1Q = 0.002
ERRO_2Q = 0.01

print("=" * 70)
print("COLETA REAL (Bluesky/Mastodon/Lemmy) + JIGSAW + BLOCO 4 COMPLETO")
print("(sem IBM Quantum real)")
print("=" * 70)


# ============================================================================
# 1) COLETA DE DADOS REAIS
# ============================================================================

print("\n[1] Coleta de dados reais (Bluesky, Mastodon, Lemmy)")

# --- 1.1 Bluesky (autenticado, paginado) ---

IDENTIFIER = input("Handle Bluesky (ex.: seuusuario.bsky.social): ").strip()
APP_PASSWORD = getpass.getpass("App Password - Bluesky: ").strip()

SESSION_URL = "https://bsky.social/xrpc/com.atproto.server.createSession"
resp = requests.post(SESSION_URL, json={"identifier": IDENTIFIER, "password": APP_PASSWORD})
resp.raise_for_status()
ACCESS_TOKEN = resp.json()["accessJwt"]
del APP_PASSWORD
print("[Bluesky] autenticado com sucesso!")

BLUESKY_API = "https://api.bsky.app/xrpc/app.bsky.feed.searchPosts"

TERMOS_BUSCA_BLUESKY = [
    "cyberbullying", "online harassment", "hate speech", "self harm support",
    "threat online", "internet safety", "death threat", "domestic violence",
    "child safety online", "doxxing", "online scam", "phishing attempt",
    "harassment campaign", "revenge porn", "extremist content",
    "python programming", "cooking recipe", "travel tips", "movie review",
    "music festival", "gardening tips", "football match", "book recommendation",
]


def coletar_bluesky_paginado(termos, alvo_total, limite_por_pagina=100, max_paginas_por_termo=10, pausa=0.4):
    headers = {"Authorization": f"Bearer {ACCESS_TOKEN}", "User-Agent": "Pesquisa-TCC/1.0"}
    registros = []
    for termo in termos:
        if len(registros) >= alvo_total:
            break
        cursor = None
        for _ in range(max_paginas_por_termo):
            if len(registros) >= alvo_total:
                break
            params = {"q": termo, "limit": limite_por_pagina, "sort": "latest"}
            if cursor:
                params["cursor"] = cursor
            try:
                r = requests.get(BLUESKY_API, params=params, headers=headers, timeout=20)
                r.raise_for_status()
                data = r.json()
                posts = data.get("posts", [])
                if not posts:
                    break
                for p in posts:
                    record = p.get("record", {})
                    texto = record.get("text", "")
                    if not texto:
                        continue
                    registros.append({
                        "text_brute": texto, "origem": "bluesky", "termo_busca": termo,
                        "autor": p.get("author", {}).get("handle", ""), "uri": p.get("uri", ""),
                        "criado_em": record.get("createdAt", ""),
                    })
                cursor = data.get("cursor")
                if not cursor:
                    break
            except Exception as e:
                print(f"[Bluesky] erro em '{termo}': {e}")
                break
            time.sleep(pausa)
        print(f"[Bluesky] '{termo}': acumulado = {len(registros)}")
    return pd.DataFrame(registros)


df_bluesky = coletar_bluesky_paginado(TERMOS_BUSCA_BLUESKY, ALVO_BLUESKY)
df_bluesky = df_bluesky.drop_duplicates(subset="text_brute").reset_index(drop=True)
print(f"[Bluesky] total apos deduplicacao: {len(df_bluesky)} (meta: {ALVO_BLUESKY})")

# --- 1.2 Mastodon (publico, sem autenticacao) ---

INSTANCIAS_MASTODON = [
    "https://mastodon.social", "https://mastodon.online",
    "https://mstdn.social", "https://fosstodon.org",
]
HASHTAGS_MASTODON = [
    "cyberbullying", "onlineharassment", "hatespeech", "selfharm",
    "internetsafety", "onlinesafety", "doxxing", "cybersecurity",
    "mentalhealth", "domesticviolence",
    "cooking", "travel", "photography", "gaming", "python", "music",
]


def limpar_html_mastodon(html):
    if not html:
        return ""
    return BeautifulSoup(html, "html.parser").get_text(" ", strip=True)


def coletar_mastodon(instancias, hashtags, alvo_total, limite_por_pagina=40, max_paginas=8, pausa=0.3):
    registros, vistos = [], set()
    for instancia in instancias:
        if len(registros) >= alvo_total:
            break
        for hashtag in hashtags:
            if len(registros) >= alvo_total:
                break
            url = f"{instancia}/api/v1/timelines/tag/{hashtag}"
            max_id = None
            for _ in range(max_paginas):
                if len(registros) >= alvo_total:
                    break
                params = {"limit": limite_por_pagina}
                if max_id:
                    params["max_id"] = max_id
                try:
                    r = requests.get(url, params=params, timeout=15)
                    if r.status_code != 200:
                        break
                    statuses = r.json()
                    if not statuses:
                        break
                    for s in statuses:
                        texto = limpar_html_mastodon(s.get("content", ""))
                        if not texto or texto in vistos:
                            continue
                        vistos.add(texto)
                        registros.append({
                            "text_brute": texto, "origem": "mastodon", "termo_busca": hashtag,
                            "autor": (s.get("account") or {}).get("acct", ""), "uri": s.get("url", ""),
                            "criado_em": s.get("created_at", ""), "instancia": instancia,
                        })
                    max_id = statuses[-1]["id"]
                except Exception as e:
                    print(f"[Mastodon] erro em {instancia} #{hashtag}: {e}")
                    break
                time.sleep(pausa)
            print(f"[Mastodon] {instancia} #{hashtag}: acumulado = {len(registros)}")
    return pd.DataFrame(registros)


df_mastodon = coletar_mastodon(INSTANCIAS_MASTODON, HASHTAGS_MASTODON, ALVO_MASTODON)
df_mastodon = df_mastodon.drop_duplicates(subset="text_brute").reset_index(drop=True) if len(df_mastodon) else df_mastodon
print(f"[Mastodon] total apos deduplicacao: {len(df_mastodon)} (meta: {ALVO_MASTODON})")

# --- 1.3 Lemmy (publico, sem autenticacao) ---

INSTANCIAS_LEMMY = [
    "https://lemmy.world", "https://lemmy.ml",
    "https://sh.itjust.works", "https://beehaw.org",
]
TERMOS_BUSCA_LEMMY = [
    "cyberbullying", "online harassment", "hate speech", "self harm",
    "death threat", "domestic violence", "doxxing", "online scam",
    "phishing", "child safety",
    "cooking recipe", "travel tips", "programming tutorial", "gaming review",
]


def coletar_lemmy(instancias, termos, alvo_total, limite_por_pagina=50, max_paginas=6, pausa=0.3):
    registros, vistos = [], set()
    for instancia in instancias:
        if len(registros) >= alvo_total:
            break
        for termo in termos:
            if len(registros) >= alvo_total:
                break
            url = f"{instancia}/api/v3/search"
            for pagina in range(1, max_paginas + 1):
                if len(registros) >= alvo_total:
                    break
                params = {"q": termo, "type_": "Posts", "listing_type": "All",
                          "sort": "New", "page": pagina, "limit": limite_por_pagina}
                try:
                    r = requests.get(url, params=params, timeout=15)
                    if r.status_code != 200:
                        break
                    data = r.json()
                    posts = data.get("posts", [])
                    if not posts:
                        break
                    for item in posts:
                        post = item.get("post", {})
                        titulo, corpo = post.get("name", "") or "", post.get("body", "") or ""
                        texto = (titulo + ". " + corpo).strip(". ").strip()
                        if not texto or texto in vistos:
                            continue
                        vistos.add(texto)
                        registros.append({
                            "text_brute": texto, "origem": "lemmy", "termo_busca": termo,
                            "autor": (item.get("creator") or {}).get("name", ""),
                            "uri": post.get("ap_id", ""), "criado_em": post.get("published", ""),
                            "instancia": instancia,
                        })
                except Exception as e:
                    print(f"[Lemmy] erro em {instancia} '{termo}': {e}")
                    break
                time.sleep(pausa)
            print(f"[Lemmy] {instancia} '{termo}': acumulado = {len(registros)}")
    return pd.DataFrame(registros)


df_lemmy = coletar_lemmy(INSTANCIAS_LEMMY, TERMOS_BUSCA_LEMMY, ALVO_LEMMY)
df_lemmy = df_lemmy.drop_duplicates(subset="text_brute").reset_index(drop=True) if len(df_lemmy) else df_lemmy
print(f"[Lemmy] total apos deduplicacao: {len(df_lemmy)} (meta: {ALVO_LEMMY})")

PLATAFORMAS = ["bluesky", "mastodon", "lemmy"]
DFS_REAIS = {"bluesky": df_bluesky, "mastodon": df_mastodon, "lemmy": df_lemmy}

for nome in PLATAFORMAS:
    DFS_REAIS[nome].to_csv(f"data/{nome}-posts.csv", index=False)
print("[1] Coletas salvas em data/bluesky-posts.csv, data/mastodon-posts.csv, data/lemmy-posts.csv")


# ============================================================================
# 2) JIGSAW (treino/teste) + LIMPEZA
# ============================================================================

print("\n[2] Carregando Jigsaw e preparando split treino/teste...")

nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

jigsaw = load_dataset("thesofakillers/jigsaw-toxic-comment-classification-challenge", split="train")
df_jigsaw = jigsaw.to_pandas()
cols_tox = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
df_jigsaw["label"] = (df_jigsaw[cols_tox].sum(axis=1) > 0).astype(int)

n_por_classe = N_TREINO // 2
df_risco = df_jigsaw[df_jigsaw["label"] == 1].sample(n=n_por_classe, random_state=SEED)
df_seguro = df_jigsaw[df_jigsaw["label"] == 0].sample(n=n_por_classe, random_state=SEED)
df_treino = pd.concat([df_risco, df_seguro], ignore_index=True)
df_treino = df_treino.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
df_treino = df_treino.rename(columns={"comment_text": "text_brute"})[["text_brute", "label"]]

stops_en = set(stopwords.words("english"))
for palavra in ["not", "no", "nor", "never"]:
    stops_en.discard(palavra)


def limpar_texto(texto):
    if pd.isna(texto) or texto == "":
        return ""
    texto = texto.lower()
    texto = re.sub(r'http\S+|www\.\S+', ' ', texto)
    texto = re.sub(r'[^a-z\s]', ' ', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    palavras = [p for p in texto.split() if p not in stops_en]
    return " ".join(palavras)


df_treino["text_clear"] = df_treino["text_brute"].apply(limpar_texto)
df_treino = df_treino[df_treino["text_clear"] != ""].reset_index(drop=True)

for nome in PLATAFORMAS:
    df = DFS_REAIS[nome]
    if len(df) > 0:
        df["text_clear"] = df["text_brute"].apply(limpar_texto)
        df.drop(df[df["text_clear"] == ""].index, inplace=True)
        df.reset_index(drop=True, inplace=True)

print(f"[2] Treino apos limpeza: {len(df_treino)}")
for nome in PLATAFORMAS:
    print(f"    {nome:9s} apos limpeza: {len(DFS_REAIS[nome])}")


# ============================================================================
# 3) EMBEDDINGS SBERT + PIPELINE CLASSICO (p/ ter predicao_classica por plataforma)
# ============================================================================

print("\n[3] Gerando embeddings SBERT...")
modelo_embed = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
emb_treino = modelo_embed.encode(df_treino["text_clear"].tolist(), batch_size=64, show_progress_bar=True)

EMB_REAIS = {}
for nome in PLATAFORMAS:
    df = DFS_REAIS[nome]
    EMB_REAIS[nome] = modelo_embed.encode(df["text_clear"].tolist(), batch_size=64, show_progress_bar=True) \
        if len(df) else np.empty((0, 384))
    print(f"    Embeddings {nome:9s}: {EMB_REAIS[nome].shape}")

idx_treino_ref, idx_teste = train_test_split(
    np.arange(len(df_treino)), test_size=0.2, stratify=df_treino["label"], random_state=SEED
)
textos_ref = df_treino.loc[idx_treino_ref, "text_clear"].tolist()
labels_ref = df_treino.loc[idx_treino_ref, "label"].tolist()
emb_ref = emb_treino[idx_treino_ref]

textos_teste = df_treino.loc[idx_teste, "text_clear"].tolist()
labels_teste = df_treino.loc[idx_teste, "label"].tolist()
emb_teste = emb_treino[idx_teste]
print(f"[3] Referencia: {len(textos_ref)} | Teste: {len(textos_teste)}")

print("[3] Carregando cross-encoder (reranker)...")
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')


def classificar_por_similaridade(textos_query, textos_ref_, labels_ref_, matriz_sim, k=K):
    preds = []
    for i in range(len(textos_query)):
        top_k_idx = np.argsort(matriz_sim[i])[::-1][:k]
        pares = [[textos_query[i], textos_ref_[j]] for j in top_k_idx]
        scores_rerank = reranker.predict(pares, batch_size=k)
        melhor_idx_ref = top_k_idx[int(np.argmax(scores_rerank))]
        preds.append(int(labels_ref_[melhor_idx_ref]))
    return preds


print("[3] Classificando plataformas reais com o pipeline classico (p/ concordancia no Bloco 4)...")
for nome in PLATAFORMAS:
    df = DFS_REAIS[nome]
    emb = EMB_REAIS[nome]
    if len(df) == 0:
        continue
    matriz_cos_plat = cosine_similarity(emb, emb_ref)
    preds = classificar_por_similaridade(df["text_clear"].tolist(), textos_ref, labels_ref, matriz_cos_plat, k=K)
    df["predicao_classica"] = preds
    df.to_csv(f"data/results/classificacao-classica-{nome}.csv", index=False)
    print(f"    [{nome}] classificados {len(df)} posts | distribuicao: {df['predicao_classica'].value_counts().to_dict()}")


# ============================================================================
# FUNCOES QUANTICAS (encodings, fidelity, ruido) -- reaproveitadas no Bloco 4
# ============================================================================

def circuito_angle(vetor_angulos, n_qubits):
    qc = QuantumCircuit(n_qubits)
    for i, ang in enumerate(vetor_angulos):
        qc.ry(float(ang), i)
    return qc


def circuito_amplitude(vetor, n_qubits):
    vetor = np.asarray(vetor, dtype=np.float64)
    norm = np.linalg.norm(vetor)
    vetor_norm = vetor / norm if norm >= 1e-10 else np.ones(len(vetor)) / np.sqrt(len(vetor))
    qc = QuantumCircuit(n_qubits)
    qc.append(StatePreparation(vetor_norm, normalize=True), range(n_qubits))
    return qc


def circuito_feature_map_zz(vetor, n_qubits, reps=1):
    fm = ZZFeatureMap(feature_dimension=n_qubits, reps=reps)
    return fm.assign_parameters(vetor)


ENCODINGS = {"angle": circuito_angle, "amplitude": circuito_amplitude, "feature_map_zz": circuito_feature_map_zz}


def n_qubits_para(nome_enc, d):
    return int(np.ceil(np.log2(d))) if nome_enc == "amplitude" else d


def matriz_fidelity_ideal(builder, vecs, n_qubits):
    estados = [Statevector.from_instruction(builder(v, n_qubits)) for v in vecs]
    n = len(vecs)
    matriz = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            f = float(np.abs(estados[i].inner(estados[j])) ** 2)
            matriz[i, j] = matriz[j, i] = f
    return matriz


def _analisar_circuito(builder, vetor_exemplo, n_qubits):
    qc = builder(vetor_exemplo, n_qubits)
    qc_t = transpile(qc, basis_gates=["rz", "sx", "x", "cx"], optimization_level=1)
    contagem = qc_t.count_ops()
    return qc_t.depth(), contagem.get("cx", 0)


def _f1_loo_1nn(matriz, labels_):
    n = matriz.shape[0]
    preds = np.zeros(n, dtype=int)
    for i in range(n):
        linha = matriz[i].copy()
        linha[i] = -np.inf
        preds[i] = labels_[int(np.argmax(linha))]
    return f1_score(labels_, preds, zero_division=0)


def circuito_swap_test_generico(builder, vec_a, vec_b, n_qubits):
    total = 1 + 2 * n_qubits
    q = QuantumRegister(total, "q")
    c = ClassicalRegister(1, "resultado")
    qc = QuantumCircuit(q, c)
    reg_a = list(range(1, 1 + n_qubits))
    reg_b = list(range(1 + n_qubits, 1 + 2 * n_qubits))
    qc.append(builder(vec_a, n_qubits).to_instruction(), reg_a)
    qc.append(builder(vec_b, n_qubits).to_instruction(), reg_b)
    qc.h(0)
    for qa_i, qb_i in zip(reg_a, reg_b):
        qc.cswap(0, qa_i, qb_i)
    qc.h(0)
    qc.measure(0, c[0])
    return qc


noise_model = NoiseModel()
noise_model.add_all_qubit_quantum_error(depolarizing_error(ERRO_1Q, 1), ["rz", "sx", "x"])
noise_model.add_all_qubit_quantum_error(depolarizing_error(ERRO_2Q, 2), ["cx"])
BASIS_RUIDO = ["rz", "sx", "x", "cx"]
sim_ruidoso = AerSimulator(noise_model=noise_model, basis_gates=BASIS_RUIDO)


def concordancia_com_classico_real(builder, n_qubits, pca_d, scaler_d, usa_angulos):
    """Para cada plataforma, amostra N_AMOSTRA_CONCORDANCIA posts, roda o encoding
    no ambiente IDEAL e mede a concordancia com a predicao classica ja salva."""
    concordancias = {}
    for nome in PLATAFORMAS:
        df = DFS_REAIS[nome]
        emb = EMB_REAIS[nome]
        if len(df) == 0 or "predicao_classica" not in df.columns:
            continue
        n_amostra = min(N_AMOSTRA_CONCORDANCIA, len(df))
        idx_amostra = df.sample(n_amostra, random_state=SEED).index
        emb_pca = pca_d.transform(emb[idx_amostra])
        vecs_amostra = scaler_d.transform(emb_pca) if usa_angulos else emb_pca

        # referencia: usa os mesmos textos de referencia (Jigsaw treino), projetados no mesmo PCA/escala
        emb_ref_pca = pca_d.transform(emb_ref)
        vecs_ref = scaler_d.transform(emb_ref_pca) if usa_angulos else emb_ref_pca

        estados_ref = [Statevector.from_instruction(builder(v, n_qubits)) for v in vecs_ref]
        preds = []
        for v in vecs_amostra:
            psi_q = Statevector.from_instruction(builder(v, n_qubits))
            scores = np.array([np.abs(psi_q.inner(psi_r)) ** 2 for psi_r in estados_ref])
            idx_mais_proximo = int(np.argmax(scores))
            preds.append(int(labels_ref[idx_mais_proximo]))  # vizinho mais proximo (sem rerank, p/ velocidade)
        concordancia = np.mean(np.array(preds) == df.loc[idx_amostra, "predicao_classica"].values)
        concordancias[nome] = round(float(concordancia), 4)
    return concordancias


# ============================================================================
# 4) BLOCO 4 -- MATRIZ EXPERIMENTAL COMPLETA
#    Qubits x Shots x Ambiente(ideal/ruidoso) x Encoding, repeticoes>=10
# ============================================================================

print("\n" + "=" * 70)
print("[4] BLOCO 4 -- Matriz experimental completa")
print("=" * 70)

labels_arr_full = np.asarray(labels_teste)
idx_risco_t = np.where(labels_arr_full == 1)[0]
idx_seguro_t = np.where(labels_arr_full == 0)[0]
rng4 = np.random.default_rng(SEED)
n_pc4 = N_AMOSTRA_B4 // 2
idx_amostra_4 = np.concatenate([
    rng4.choice(idx_risco_t, size=min(n_pc4, len(idx_risco_t)), replace=False),
    rng4.choice(idx_seguro_t, size=min(n_pc4, len(idx_seguro_t)), replace=False),
])
rng4.shuffle(idx_amostra_4)
labels_amostra_4 = labels_arr_full[idx_amostra_4]
emb_amostra_4 = emb_teste[idx_amostra_4]
N4 = len(idx_amostra_4)
matriz_cos_amostra_4 = cosine_similarity(emb_amostra_4, emb_amostra_4)
print(f"Amostra Bloco 4: {N4} textos, {N4 * (N4 - 1) // 2} pares por configuracao")


def _spearman_vs_classica(matriz):
    iu = np.triu_indices(matriz.shape[0], k=1)
    rho, _ = spearmanr(matriz_cos_amostra_4[iu], matriz[iu])
    return float(rho)


def _mae_vs_ideal(m_ruido, m_ideal):
    iu = np.triu_indices(m_ideal.shape[0], k=1)
    return float(np.mean(np.abs(m_ruido[iu] - m_ideal[iu])))


resultados_b4 = []
seed_counter = 0
pares_idx_4 = [(i, j) for i in range(N4) for j in range(i + 1, N4)]

for d in D_LIST:
    print(f"\n--- Dimensao PCA = {d} ---")
    pca_d = PCA(n_components=d, random_state=SEED).fit(emb_ref)
    emb_amostra_4_pca = pca_d.transform(emb_amostra_4)
    scaler_d = MinMaxScaler(feature_range=(0, np.pi)).fit(pca_d.transform(emb_ref))
    ang_amostra_4 = scaler_d.transform(emb_amostra_4_pca)

    for nome_enc, builder in ENCODINGS.items():
        n_q = n_qubits_para(nome_enc, d)
        usa_angulos = nome_enc != "amplitude"
        vecs = ang_amostra_4 if usa_angulos else emb_amostra_4_pca
        total_qubits_swap = 1 + 2 * n_q
        profundidade, gates_2q = _analisar_circuito(builder, vecs[0], n_q)

        # --- ambiente ideal (barato: produto interno direto de statevectors) ---
        t0 = time.time()
        matriz_ideal = matriz_fidelity_ideal(builder, vecs, n_q)
        tempo_ideal = time.time() - t0

        concordancias = concordancia_com_classico_real(builder, n_q, pca_d, scaler_d, usa_angulos)

        resultados_b4.append({
            "n_dim_pca": d, "encoding": nome_enc, "n_qubits": n_q, "ambiente": "ideal",
            "shots": None, "repeticao": None,
            "f1": round(_f1_loo_1nn(matriz_ideal, labels_amostra_4), 4),
            "spearman_vs_classica": round(_spearman_vs_classica(matriz_ideal), 4),
            "mae_vs_ideal": 0.0,
            "profundidade_circuito": profundidade, "portas_2q": gates_2q,
            "tempo_execucao_s": round(tempo_ideal, 4),
            **{f"concordancia_{nome}": v for nome, v in concordancias.items()},
        })
        print(f"[{nome_enc:15s} d={d:2d}] ideal: f1={resultados_b4[-1]['f1']:.3f} "
              f"spearman={resultados_b4[-1]['spearman_vs_classica']:.3f}")

        # --- ambiente ruidoso (so se o custo de qubits for razoavel) ---
        if total_qubits_swap > MAX_QUBITS_SWAP_TEST:
            print(f"[{nome_enc:15s} d={d:2d}] ruidoso PULADO "
                  f"(precisaria de {total_qubits_swap} qubits > {MAX_QUBITS_SWAP_TEST})")
            continue

        circuitos_base = [circuito_swap_test_generico(builder, vecs[i], vecs[j], n_q) for i, j in pares_idx_4]
        circuitos_t = transpile(circuitos_base, sim_ruidoso, basis_gates=BASIS_RUIDO, optimization_level=1)

        for shots in SHOTS_LIST:
            for rep in range(N_REPETICOES_B4):
                seed_counter += 1
                t0 = time.time()
                resultado = sim_ruidoso.run(circuitos_t, shots=shots, seed_simulator=seed_counter).result()
                tempo_ruidoso = time.time() - t0

                matriz_ruidosa = np.eye(N4)
                for (i, j), circ in zip(pares_idx_4, circuitos_t):
                    counts = resultado.get_counts(circ)
                    total_s = sum(counts.values())
                    p0 = counts.get("0", 0) / total_s
                    matriz_ruidosa[i, j] = matriz_ruidosa[j, i] = max(0.0, 2 * p0 - 1)

                resultados_b4.append({
                    "n_dim_pca": d, "encoding": nome_enc, "n_qubits": n_q, "ambiente": "ruidoso",
                    "shots": shots, "repeticao": rep,
                    "f1": round(_f1_loo_1nn(matriz_ruidosa, labels_amostra_4), 4),
                    "spearman_vs_classica": round(_spearman_vs_classica(matriz_ruidosa), 4),
                    "mae_vs_ideal": round(_mae_vs_ideal(matriz_ruidosa, matriz_ideal), 4),
                    "profundidade_circuito": profundidade, "portas_2q": gates_2q,
                    "tempo_execucao_s": round(tempo_ruidoso, 4),
                })
            print(f"[{nome_enc:15s} d={d:2d}] ruidoso shots={shots}: {N_REPETICOES_B4} repeticoes ok")

df_b4 = pd.DataFrame(resultados_b4)
df_b4.to_csv("data/results/bloco4-experimentos-raw.csv", index=False)
print("\nSalvo: data/results/bloco4-experimentos-raw.csv")

df_ruidoso4 = df_b4[df_b4["ambiente"] == "ruidoso"]
df_b4_resumo = (
    df_ruidoso4.groupby(["n_dim_pca", "encoding", "n_qubits", "shots"])
    .agg(f1_media=("f1", "mean"), f1_desvio=("f1", "std"),
         spearman_media=("spearman_vs_classica", "mean"), spearman_desvio=("spearman_vs_classica", "std"),
         mae_vs_ideal_media=("mae_vs_ideal", "mean"), mae_vs_ideal_desvio=("mae_vs_ideal", "std"),
         tempo_medio_s=("tempo_execucao_s", "mean"))
    .round(4).reset_index()
)

df_ideal4 = df_b4[df_b4["ambiente"] == "ideal"].drop(
    columns=["ambiente", "shots", "repeticao", "mae_vs_ideal"]
).rename(columns={"f1": "f1_ideal", "spearman_vs_classica": "spearman_ideal"})

df_b4_resumo = df_b4_resumo.merge(
    df_ideal4[["n_dim_pca", "encoding", "f1_ideal", "spearman_ideal"]],
    on=["n_dim_pca", "encoding"], how="left",
)
df_b4_resumo.to_csv("data/results/bloco4-experimentos-resumo.csv", index=False)
print("Salvo: data/results/bloco4-experimentos-resumo.csv")
print("\nResumo (ruidoso, media +/- desvio):")
print(df_b4_resumo.to_string(index=False))

print("\n" + "=" * 70)
print("CONCLUIDO. Coletas em data/, resultados do Bloco 4 em data/results/")
print("=" * 70)