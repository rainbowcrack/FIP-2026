# Abordagem Híbrida com Embeddings e Reranking Clássico-Quântico para Detecção de Linguagem Tóxica em Chats Online

## Objetivo
Desenvolver e comparar diferentes pipelines de NPL para identificar e ranquear mensagens potencialmente associadas à linguagem de risco em conversas online.

## Arquitetura / Metodologia proposta

| Texto Bruto (BlueSky, Mastodon e Lemmy) | Pré-processamento | Embeddings | Similaridade inicial | Seleção Top-K | Reranking | Classificação final |
| -------------------- | ----------------- | ---------- | -------------------- | ------------- | --------- | ------------------- |

## Database (treinamento)
* BlueSky: rede social descentralizada, parecida com o X/Twitter, baseada no protocolo AT. 
* Mastodon: rede social descentralizada, parecida com o X/Twitter, mas formada por servidores independentes.
* Lemmy: plataforma descentraliada de fóruns e comunidades, parecida com o Reddit.

> Foram utilizados 700 exemplos de posts potencialmente nocivos de cada plataforma e 1.000 exemplos do dataset Jigsaw Toxic Comment Classification (baixados do Hugging Face), para atuar como dados rotulados e poder usados como métricas como matriz de confusão, f1-score...

## Resultados
No README.md na pasta `src` e no artigo em desenvolvimento.

## Estrutura de pastas
* **src**: códigos python e Notebook Python com as simulações/pipelines do experimento;
* **img**: imagens gerais usadas nos README.md;
* **data**: resultados da pesquisa, desde configuração na raiz da pasta, até resultados e comparações em /results e /results/real em máquina quântica IBM.
* **articles**: desenvolvimento do artigo e código fonte do overleaf, onde contém o `main.tex` e o .pdf atualizado de forma contínua. 

## Sugestões do Orientador
* usar embeddings clássicos prontos, BERT leve ou Setence Transformers;
* reduzir os embeddings para poucas dimensões (quibits limitados dependem dessa redução);
* implementar talvez só a similaridade, a comparação top-k é um reranking simples.

(Similariedade clássica, cosseno, produto escalar) e a similariedade quântica, mesmo sendo simulada (fidelity, quantum kernel, swap test)
[Hugging Face](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

## Sugestões de livros dado pelo Orientador
Repositório respectivo ao FIP - PUC Minas, sobre criptografia pós-quântica.
* https://link.springer.com/chapter/10.1007/978-3-031-88881-6_6
* https://ieeexplore.ieee.org/document/10288193
* https://link.springer.com/chapter/10.1007/978-3-031-50887-5_33
* https://periodicos.ufmg.br/index.php/revistadaufmg/article/view/47605
* https://journal.ekantara.com/forsec/article/view/5
* https://www.sciencedirect.com/science/article/abs/pii/S174228761830344X
* https://mswmanagementj.com/index.php/home/article/view/960
* https://arxiv.org/abs/2402.00922
