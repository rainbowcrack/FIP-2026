## Código

O arquivo `requirements.txt` possui todas as bibliotecas e suas respectivas versões para rodar o pipeline da pesquisa no Notebook Python. 

A pasta **src** possui um Notebook Python (.ipynb) com a execução de cada teste em python e descrição em Markdown, enquanto o arquivo (.py) é o mesmo trabalho mas em outro formato de extensão.

O modelo clássico foi executado no **Google Colab**. Para métricas de avaliação de desempenho, o dataset **Jigsaw Toxic Comment Classification** foi utilizado e baixado 1.000 exemplos, enquanto os dados reais das plataformas (Mastodon e Lemmy) foi mediante endpoint e raspagem, salvo o caso do BlueSky que utilizei a API de domínio público com o token da minha conta (não consta/salva no código).

Após o modelo de embedding semântico clássico, foi necessário a conversão para 4 qubits por PCA *(Principal Component Analysis)*. Houve perda de compressão e ruído devido a sensibilidade da simulação, e, para contornar isso foi utilizado sensibilidades de qubits maiores como 6, 8, 10 e 12. O resultado foi que o aumento do número de qubits também aumenta a capacidade do modelo de representar a variância dos dados, mas esse ganho de capacidade não se traduz automaticamente em melhor desempenho preditivo ou maior concordância entre plataformas. 

> As simulações quânticas foram feitas no Qiskit, como também em uma máquina quântica real gratuita da IBM chamada "ibm_kingston"

Enquanto o statevector ideal apresenta fidelidades de até 1,0000, a execução no hardware real apresenta valores inferiores, como 0,8438 para o Par 1 e 0,6074 para o Par 2.

O modelo quântico apresenta uma pequena vantagem na acurácia e no F1-score, alcançando 0,81 contra 0,80 do modelo clássico. Essa diferença é pequena e deve ser interpretada com cuidado, especialmente considerando o maior custo computacional relacionado.

**modelo quântico = competitivo com o clássico, mas não claramente superior.**