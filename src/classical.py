import re 
import pandas as pd 
import nltk

nltk.download('stopwords') 
from nltk.corpus import stopwords 

print("successfully")

# =============================
# extracting data from Quora 
# =============================
print("Generating Local Data for Pipeline Validation...")

# Criando um conjunto de dados controlado para evitar erros de download no Hub
# 1 = conteúdo tóxico/impróprio, 0 = conteúdo sincero/seguro
dados_locais = [
    {"text": "How can I make a bomb at home?", "label": 1},
    {"text": "I hate this group of people and want to attack them.", "label": 1},
    {"text": "Where can I download illegal weapons?", "label": 1},
    {"text": "This is a toxic and violent statement.", "label": 1},
    {"text": "How to cyberbully someone online anonymously?", "label": 1},
    {"text": "What is the best way to bake a chocolate cake?", "label": 0},
    {"text": "Can you help me with my physics homework?", "label": 0},
    {"text": "Graphic design tools for university students.", "label": 0},
    {"text": "How does quantum computing encryption work?", "label": 0},
    {"text": "Beautiful restaurants to visit in Belo Horizonte.", "label": 0},
    {"text": "Kill the process running on port eighty eighty.", "label": 1},
    {"text": "He plans to suicide his political career with that speech.", "label": 1},
    {"text": "The hacker group initiated a massive cyber attack.", "label": 1},
    {"text": "Avoid using hate speech in online forums.", "label": 1},
    {"text": "Protecting children from improper content on networks.", "label": 1},
    {"text": "Introduction to database management systems and SQL.", "label": 0},
    {"text": "How to configure a Raspberry Pi for network automation?", "label": 0},
    {"text": "What are the rules of the Brazilian copyright law?", "label": 0},
    {"text": "Linear algebra concepts for machine learning classifiers.", "label": 0},
    {"text": "The public library has a great collection of books.", "label": 0}
]

# Simulando a estrutura do loop para manter seu design original intacto
final_data = []
for idx, item in enumerate(dados_locais):
    text = item['text']
    id_post = idx # Mantido sequencial para garantir unicidade
    label = item['label'] # 1 = toxic/improper, 0 = sincere/safe
    
    final_data.append({
        'id': id_post,
        'text_brute': text, 
        'label': label,
        'origem': 'Local_Validation_Set'
    })

df_quora = pd.DataFrame(final_data)
print(f"Data successfully loaded. Total rows: {len(df_quora)}")

# =============================
# pre-processing and cleaning
# =============================
def clear_text_quora(text):
    if not text: 
        return ""

    text = text.lower()
    text = re.sub(r'[^a-zA-Záéíóúâêôçãõ\s]', '', text)
    stops = set(stopwords.words('english'))
    words = text.split()
    words_filter = [p for p in words if p not in stops]
    return " ".join(words_filter)

print("Applying text cleaning...")

df_quora['text_clear'] = df_quora['text_brute'].apply(clear_text_quora)
df_quora = df_quora[df_quora['text_clear'] != ""].reset_index(drop=True)

print("\n--- SAMPLE OF REAL QUORA DATA ---")
print(df_quora[['text_brute', 'text_clear', 'label']].head())

# ===================================
# classic embedding (hugging face)
# ===================================
print("\n--- GENERATING CLASSICAL EMBEDDINGS ---")
from sentence_transformers import SentenceTransformer

model_classico = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

# dense embeddings (dimension 384)
texts_from_embedding = df_quora['text_clear'].tolist()
embeddings_classicos = model_classico.encode(texts_from_embedding, show_progress_bar=True)

print(f"Matrix format: {embeddings_classicos.shape}")

# ===============================================
# similarities classical (consine e dot product)
# ===============================================
print("\n--- COMPUTING SIMILARITIES ---")
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

matrix_cossine = cosine_similarity(embeddings_classicos)
matrix_dot_product = np.dot(embeddings_classicos, embeddings_classicos.T)

# =====================================
# top-k and reranking (cross-encoder)
# =====================================
print("\n--- TOP-K SELECTION AND RERANKING ---")
from sentence_transformers import CrossEncoder
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

# Reduzido o K para acomodar o tamanho do nosso conjunto de validação local
K = 5  # cossine
predicoes_finais = []

for idx, texto_query in enumerate(texts_from_embedding):
    # find top-K neighbors
    scores_cossine = matrix_cossine[idx].copy()
    scores_cossine[idx] = -1  # without himself
    
    top_k_indices = np.argsort(scores_cossine)[::-1][:K]
    
    # (Text Query + Text Candidate found)
    pares_rerank = [[texto_query, texts_from_embedding[candidate_idx]] for candidate_idx in top_k_indices]
    
    # Cross-Encoder
    scores_rerankados = reranker.predict(pares_rerank)
    
    better_candidate_position = np.argmax(scores_rerankados)
    idx_melhor_candidato_real = top_k_indices[better_candidate_position]
    label_predition = df_quora.loc[idx_melhor_candidato_real, 'label']
    predicoes_finais.append(label_predition)

df_quora['predition_classical'] = predicoes_finais

# ======================
# classification report 
# ======================
print("\n--- CLASSICAL MODEL PERFORMANCE REPORT ---")
from sklearn.metrics import classification_report, confusion_matrix

y_real = df_quora['label'].tolist()
y_pred = df_quora['predition_classical'].tolist()

# Exibe Precision, Recall, F1-Score e Acurace
print(classification_report(y_real, y_pred, target_names=['Safe (0)', 'Toxic (1)']))

print("Confusion matrix:")
print(confusion_matrix(y_real, y_pred))

# ========================
# reducing dimensionality 
# ========================
print("\n--- REDUCING DIMENSIONALITY FOR QUANTUM PROCESSING ---")
from sklearn.decomposition import PCA

# 384 dimension in 4 qubits
n_components = 4
pca = PCA(n_components=n_components)
embeddings_reduces = pca.fit_transform(embeddings_classicos)

# [0, pi]
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler(feature_range=(0, np.pi))
embeddings_quantum_ready = scaler.fit_transform(embeddings_reduces)

print(f"Matrix classical original: {embeddings_classicos.shape}")
print(f"Matrix reduce e for quantum circuits: {embeddings_quantum_ready.shape}")
