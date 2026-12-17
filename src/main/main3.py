# -*- coding: utf-8 -*-
"""
main6.py -- Continua o Bloco 4 (d=8 restante, d=10, d=12) o mais rapido
possivel: monta a fila INTEIRA de tudo que falta e distribui entre todos
os processos disponiveis. Cada resultado e gravado no CSV assim que fica
pronto (pode ficar fora de ordem -- e so ordenar depois).

FIX vs main5.py: Python 3.14 usa "forkserver" por padrao no Linux, que
REIMPORTA o script em cada worker (recarregando dataset/embeddings do
zero, travando tudo). Aqui forcamos o metodo "fork" classico, que so
duplica a memoria ja pronta do processo principal -- sem reimportar nada.

Uso:
    pip install -r requirements.txt
    python main6.py
"""

import os
import re
import time
import warnings
import multiprocessing as mp
import numpy as np
import pandas as pd
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from scipy.stats import spearmanr
from concurrent.futures import ProcessPoolExecutor, as_completed

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.quantum_info import Statevector
from qiskit.circuit.library import StatePreparation, ZZFeatureMap
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

warnings.filterwarnings("ignore")
os.makedirs("data/results", exist_ok=True)

try:
    mp.set_start_method("fork")
except RuntimeError:
    pass
_MP_CTX = mp.get_context("fork")

N_TREINO = 1000
SEED = 42
D_LIST = [8, 10, 12]
SHOTS_LIST = [256, 512, 1024, 4096]
N_REPETICOES_B4 = 10
N_AMOSTRA_B4 = 10
N_AMOSTRA_CONCORDANCIA = 150
MAX_QUBITS_SWAP_TEST = 25
ERRO_1Q = 0.002
ERRO_2Q = 0.01
N_WORKERS = max(1, os.cpu_count() or 2)

RAW_CSV_PATH = "data/results/bloco4-experimentos-raw.csv"
RESUMO_CSV_PATH = "data/results/bloco4-experimentos-resumo.csv"
PLATAFORMAS = ["bluesky", "mastodon", "lemmy"]

print("=" * 70)
print(f"main5.py -- fila unica, {N_WORKERS} processos em paralelo (d=8,10,12)")
print("=" * 70)

# ---------------------------------------------------------------------------
# 1) CSVs classificados
# ---------------------------------------------------------------------------
DFS_REAIS = {}
for nome in PLATAFORMAS:
    df = pd.read_csv(f"data/results/classificacao-classica-{nome}.csv")
    df["text_clear"] = df["text_clear"].fillna("")
    DFS_REAIS[nome] = df
    print(f"[1] {nome}: {len(df)} posts carregados")

FIELDNAMES_B4 = [
    "n_dim_pca", "encoding", "n_qubits", "ambiente", "shots", "repeticao",
    "f1", "spearman_vs_classica", "mae_vs_ideal", "profundidade_circuito",
    "portas_2q", "tempo_execucao_s",
    "concordancia_bluesky", "concordancia_mastodon", "concordancia_lemmy",
]

if os.path.exists(RAW_CSV_PATH) and os.path.getsize(RAW_CSV_PATH) > 0:
    df_existente = pd.read_csv(RAW_CSV_PATH)
    print(f"[2] Progresso existente: {len(df_existente)} linhas em {RAW_CSV_PATH}")
else:
    df_existente = pd.DataFrame(columns=FIELDNAMES_B4)
    print("[2] Nenhum progresso anterior -- comecando do zero.")


def ideal_ja_feito(d, encoding):
    sub = df_existente[(df_existente.n_dim_pca == d) & (df_existente.encoding == encoding)
                        & (df_existente.ambiente == "ideal")]
    return len(sub) > 0


def ruidoso_ja_feito(d, encoding, shots, rep):
    sub = df_existente[(df_existente.n_dim_pca == d) & (df_existente.encoding == encoding)
                        & (df_existente.ambiente == "ruidoso")
                        & (df_existente.shots == shots) & (df_existente.repeticao == rep)]
    return len(sub) > 0


def grava_linha_b4(linha):
    linha_completa = {c: linha.get(c, None) for c in FIELDNAMES_B4}
    pd.DataFrame([linha_completa], columns=FIELDNAMES_B4).to_csv(
        RAW_CSV_PATH, mode="a",
        header=not os.path.exists(RAW_CSV_PATH) or os.path.getsize(RAW_CSV_PATH) == 0,
        index=False,
    )


# ---------------------------------------------------------------------------
# 3) Jigsaw + embeddings (mesmo SEED de sempre)
# ---------------------------------------------------------------------------
print("[3] Recarregando Jigsaw / split treino-teste...")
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


def limpar_texto(texto):
    if pd.isna(texto) or texto == "":
        return ""
    texto = texto.lower()
    texto = re.sub(r'http\S+|www\.\S+', ' ', texto)
    texto = re.sub(r'[^a-z\s]', ' ', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto


df_treino["text_clear"] = df_treino["text_brute"].apply(limpar_texto)
df_treino = df_treino[df_treino["text_clear"] != ""].reset_index(drop=True)

idx_treino_ref, idx_teste = train_test_split(
    np.arange(len(df_treino)), test_size=0.2, stratify=df_treino["label"], random_state=SEED
)
labels_ref = df_treino.loc[idx_treino_ref, "label"].tolist()
labels_teste = df_treino.loc[idx_teste, "label"].tolist()

print("[3] Gerando embeddings SBERT...")
modelo_embed = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
emb_treino = modelo_embed.encode(df_treino["text_clear"].tolist(), batch_size=64, show_progress_bar=True)
emb_ref = emb_treino[idx_treino_ref]
emb_teste = emb_treino[idx_teste]

EMB_REAIS = {}
for nome in PLATAFORMAS:
    EMB_REAIS[nome] = modelo_embed.encode(DFS_REAIS[nome]["text_clear"].tolist(), batch_size=64, show_progress_bar=True)

# ---------------------------------------------------------------------------
# Encodings
# ---------------------------------------------------------------------------
def circuito_angle(vetor_angulos, n_qubits):
    qc = QuantumCircuit(n_qubits)
    for i, ang in enumerate(vetor_angulos):
        qc.ry(float(ang), i)
    return qc


def circuito_amplitude(vetor, n_qubits):
    vetor = np.asarray(vetor, dtype=np.float64)
    tamanho_alvo = 2 ** n_qubits
    if len(vetor) < tamanho_alvo:
        vetor = np.pad(vetor, (0, tamanho_alvo - len(vetor)))
    norm = np.linalg.norm(vetor)
    vetor_norm = vetor / norm if norm >= 1e-10 else np.ones(tamanho_alvo) / np.sqrt(tamanho_alvo)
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


BASIS_RUIDO = ["rz", "sx", "x", "cx"]


def _novo_simulador_ruidoso():
    noise_model = NoiseModel()
    noise_model.add_all_qubit_quantum_error(depolarizing_error(ERRO_1Q, 1), ["rz", "sx", "x"])
    noise_model.add_all_qubit_quantum_error(depolarizing_error(ERRO_2Q, 2), ["cx"])
    return AerSimulator(noise_model=noise_model, basis_gates=BASIS_RUIDO, method="statevector")


def concordancia_com_classico_real(builder, n_qubits, pca_d, scaler_d, usa_angulos):
    concordancias = {}
    emb_ref_pca = pca_d.transform(emb_ref)
    vecs_ref = scaler_d.transform(emb_ref_pca) if usa_angulos else emb_ref_pca
    estados_ref = [Statevector.from_instruction(builder(v, n_qubits)) for v in vecs_ref]
    for nome in PLATAFORMAS:
        df = DFS_REAIS[nome]
        emb = EMB_REAIS[nome]
        n_amostra = min(N_AMOSTRA_CONCORDANCIA, len(df))
        idx_amostra = df.sample(n_amostra, random_state=SEED).index
        emb_pca = pca_d.transform(emb[idx_amostra])
        vecs_amostra = scaler_d.transform(emb_pca) if usa_angulos else emb_pca
        preds = []
        for v in vecs_amostra:
            psi_q = Statevector.from_instruction(builder(v, n_qubits))
            scores = np.array([np.abs(psi_q.inner(psi_r)) ** 2 for psi_r in estados_ref])
            preds.append(int(labels_ref[int(np.argmax(scores))]))
        concordancia = np.mean(np.array(preds) == df.loc[idx_amostra, "predicao_classica"].values)
        concordancias[nome] = round(float(concordancia), 4)
    return concordancias


# ---------------------------------------------------------------------------
# Amostra fixa do Bloco 4
# ---------------------------------------------------------------------------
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
pares_idx_4 = [(i, j) for i in range(N4) for j in range(i + 1, N4)]
print(f"\n[4] BLOCO 4 -- amostra: {N4} textos, {len(pares_idx_4)} pares por configuracao")


def _spearman_vs_classica(matriz):
    iu = np.triu_indices(matriz.shape[0], k=1)
    rho, _ = spearmanr(matriz_cos_amostra_4[iu], matriz[iu])
    return float(rho)


def _mae_vs_ideal(m_ruido, m_ideal):
    iu = np.triu_indices(m_ideal.shape[0], k=1)
    return float(np.mean(np.abs(m_ruido[iu] - m_ideal[iu])))


def _matriz_de_counts(circuitos_t, resultado):
    matriz = np.eye(N4)
    for (i, j), circ in zip(pares_idx_4, circuitos_t):
        counts = resultado.get_counts(circ)
        total_s = sum(counts.values())
        p0 = counts.get("0", 0) / total_s
        matriz[i, j] = matriz[j, i] = max(0.0, 2 * p0 - 1)
    return matriz


def _rodar_job(args):
    """Worker de processo: 1 repeticao (d, encoding, shots fixos) -> 1 linha pronta."""
    (circuitos_t, d, nome_enc, n_q, shots, rep, seed, matriz_ideal,
     profundidade, gates_2q) = args
    sim = _novo_simulador_ruidoso()
    t0 = time.time()
    resultado = sim.run(circuitos_t, shots=shots, seed_simulator=seed).result()
    dt = time.time() - t0
    matriz_ruidosa = _matriz_de_counts(circuitos_t, resultado)
    return {
        "n_dim_pca": d, "encoding": nome_enc, "n_qubits": n_q, "ambiente": "ruidoso",
        "shots": shots, "repeticao": rep,
        "f1": round(_f1_loo_1nn(matriz_ruidosa, labels_amostra_4), 4),
        "spearman_vs_classica": round(_spearman_vs_classica(matriz_ruidosa), 4),
        "mae_vs_ideal": round(_mae_vs_ideal(matriz_ruidosa, matriz_ideal), 4),
        "profundidade_circuito": profundidade, "portas_2q": gates_2q,
        "tempo_execucao_s": round(dt, 4),
    }


# ---------------------------------------------------------------------------
# 5) Monta a config de cada (d, encoding) pendente + a fila GLOBAL de jobs
# ---------------------------------------------------------------------------
configs = {}  # (d, encoding) -> dict com circuitos_t, matriz_ideal, profundidade, gates_2q
fila_jobs = []
seed_counter = 300000
tempo_estimado_total_serial = 0.0

print("\n[5] Preparando circuitos e estimando tempo por configuracao...")
for d in D_LIST:
    pca_d = PCA(n_components=d, random_state=SEED).fit(emb_ref)
    emb_amostra_4_pca = pca_d.transform(emb_amostra_4)
    scaler_d = MinMaxScaler(feature_range=(0, np.pi)).fit(pca_d.transform(emb_ref))
    ang_amostra_4 = scaler_d.transform(emb_amostra_4_pca)

    for nome_enc, builder in ENCODINGS.items():
        n_q = n_qubits_para(nome_enc, d)
        usa_angulos = nome_enc != "amplitude"
        vecs = ang_amostra_4 if usa_angulos else emb_amostra_4_pca
        total_qubits_swap = 1 + 2 * n_q

        precisa_ideal = not ideal_ja_feito(d, nome_enc)
        viavel_ruidoso = total_qubits_swap <= MAX_QUBITS_SWAP_TEST
        combos_faltando = (
            [(s, r) for s in SHOTS_LIST for r in range(N_REPETICOES_B4) if not ruidoso_ja_feito(d, nome_enc, s, r)]
            if viavel_ruidoso else []
        )
        if not precisa_ideal and not combos_faltando:
            print(f"[{nome_enc:15s} d={d:2d}] ja completo, pulando.")
            continue

        profundidade, gates_2q = _analisar_circuito(builder, vecs[0], n_q)
        matriz_ideal = matriz_fidelity_ideal(builder, vecs, n_q)

        if precisa_ideal:
            concordancias = concordancia_com_classico_real(builder, n_q, pca_d, scaler_d, usa_angulos)
            linha_ideal = {
                "n_dim_pca": d, "encoding": nome_enc, "n_qubits": n_q, "ambiente": "ideal",
                "f1": round(_f1_loo_1nn(matriz_ideal, labels_amostra_4), 4),
                "spearman_vs_classica": round(_spearman_vs_classica(matriz_ideal), 4),
                "mae_vs_ideal": 0.0, "profundidade_circuito": profundidade, "portas_2q": gates_2q,
                "tempo_execucao_s": 0.0,
                **{f"concordancia_{nome}": v for nome, v in concordancias.items()},
            }
            grava_linha_b4(linha_ideal)
            print(f"[{nome_enc:15s} d={d:2d}] ideal gravado: f1={linha_ideal['f1']:.3f}")

        if not viavel_ruidoso:
            print(f"[{nome_enc:15s} d={d:2d}] ruidoso PULADO ({total_qubits_swap} qubits > {MAX_QUBITS_SWAP_TEST})")
            continue
        if not combos_faltando:
            continue

        circuitos_base = [circuito_swap_test_generico(builder, vecs[i], vecs[j], n_q) for i, j in pares_idx_4]
        sim_t = _novo_simulador_ruidoso()
        circuitos_t = transpile(circuitos_base, sim_t, optimization_level=1)

        # benchmark rapido (1 shot minimo) p/ estimar tempo desta config
        shots_min = min(s for s, _ in combos_faltando)
        t0 = time.time()
        _novo_simulador_ruidoso().run(circuitos_t, shots=shots_min, seed_simulator=1).result()
        t_bench = time.time() - t0
        custo_relativo = sum(s / shots_min for s, _ in combos_faltando)
        tempo_config = t_bench * custo_relativo
        tempo_estimado_total_serial += tempo_config
        print(f"[{nome_enc:15s} d={d:2d}, {total_qubits_swap:2d} qubits] "
              f"{len(combos_faltando):3d} execucoes pendentes | "
              f"benchmark {t_bench:.1f}s@{shots_min} shots | ~{tempo_config/60:.1f} min (serial)")

        for shots, rep in combos_faltando:
            seed_counter += 1
            fila_jobs.append((circuitos_t, d, nome_enc, n_q, shots, rep, seed_counter,
                               matriz_ideal, profundidade, gates_2q))

print(f"\n[5] Fila total: {len(fila_jobs)} execucoes pendentes.")
print(f"[5] Estimativa serial: ~{tempo_estimado_total_serial/60:.1f} min "
      f"-> paralelo ({N_WORKERS} proc.): ~{tempo_estimado_total_serial/N_WORKERS/60:.1f} min "
      f"(otimista; configs mais pesadas dominam o tempo real)")

# ---------------------------------------------------------------------------
# 6) Dispara TUDO de uma vez no pool -- grava cada linha assim que chega
# ---------------------------------------------------------------------------
if fila_jobs:
    t_inicio = time.time()
    concluidos = 0
    try:
        with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=_MP_CTX) as pool:
            futuros = [pool.submit(_rodar_job, job) for job in fila_jobs]
            for fut in as_completed(futuros):
                linha = fut.result()
                grava_linha_b4(linha)
                concluidos += 1
                if concluidos % 5 == 0 or concluidos == len(fila_jobs):
                    decorrido = time.time() - t_inicio
                    restante = (decorrido / concluidos) * (len(fila_jobs) - concluidos)
                    print(f"[{concluidos}/{len(fila_jobs)}] "
                          f"d={linha['n_dim_pca']} {linha['encoding']} shots={linha['shots']} "
                          f"rep={linha['repeticao']} f1={linha['f1']:.3f} | "
                          f"decorrido={decorrido/60:.1f}min restante~{restante/60:.1f}min")
    except Exception as e:
        print(f"\n[ERRO] Execucao interrompida: {e}")
        print("Basta rodar 'python main5.py' de novo para continuar de onde parou.")
else:
    print("\nNada pendente -- tudo ja calculado.")

print("\nBLOCO 4 (d=8,10,12) -- rodada concluida.")

# ---------------------------------------------------------------------------
# Resumo final
# ---------------------------------------------------------------------------
if os.path.exists(RAW_CSV_PATH):
    df_b4 = pd.read_csv(RAW_CSV_PATH)
    df_ruidoso4 = df_b4[df_b4["ambiente"] == "ruidoso"]
    if len(df_ruidoso4) > 0:
        df_resumo = (
            df_ruidoso4.groupby(["n_dim_pca", "encoding", "n_qubits", "shots"])
            .agg(f1_media=("f1", "mean"), f1_desvio=("f1", "std"),
                 spearman_media=("spearman_vs_classica", "mean"), spearman_desvio=("spearman_vs_classica", "std"),
                 mae_vs_ideal_media=("mae_vs_ideal", "mean"), mae_vs_ideal_desvio=("mae_vs_ideal", "std"),
                 tempo_medio_s=("tempo_execucao_s", "mean"))
            .round(4).reset_index()
        )
        df_ideal4 = df_b4[df_b4["ambiente"] == "ideal"][["n_dim_pca", "encoding", "f1", "spearman_vs_classica"]]
        df_ideal4 = df_ideal4.rename(columns={"f1": "f1_ideal", "spearman_vs_classica": "spearman_ideal"})
        df_resumo = df_resumo.merge(df_ideal4, on=["n_dim_pca", "encoding"], how="left")
        df_resumo.to_csv(RESUMO_CSV_PATH, index=False)
        print(f"Salvo: {RESUMO_CSV_PATH}")
        print(df_resumo.sort_values(["n_dim_pca", "encoding", "shots"]).to_string(index=False))

print("\nFIM.")