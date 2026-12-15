# ADR-001. Uso de rede convolucional pré-treinada e escolha da EfficientNet-B0 para o reconhecimento de obras de arte pública

## Status

Proposto. Aguarda a aprovação da orientadora.

## Contexto

O projeto "Visão computacional aplicada à memória da arte pública: reconhecimento de obras por meio de CNNs via dispositivos móveis" precisa de um modelo que reconheça, a partir de uma foto tirada no celular, quatro esculturas públicas do Rio de Janeiro: *Sem Título* (Amilcar de Castro, 1996), *Retângulo Vazado* (Franz Weissmann, 1996), *O Passante* (José Resende, 1996) e *Escultura para o Rio* (Waltércio Caldas, 1997). O conjunto de dados tem apenas 170 fotos rotuladas, e o modelo deve ser pequeno e rápido o bastante para funcionar em um aparelho móvel.

O plano original previa usar somente a MobileNetV2. A orientadora pediu que a escolha da rede fosse justificada. Por isso foram comparadas quatro redes, seguindo um mesmo protocolo de treinamento e avaliação. Este registro foi escrito depois dos experimentos: documenta, de forma retrospectiva, cada escolha feita no caminho, separando o que tem apoio na literatura, o que é convenção da área e o que foi arbitrário, como recomendam Richards e Ford (2025) e Nygard (2011).

## Alternativas consideradas

Foram consideradas quatro abordagens para o reconhecimento: treinar uma rede convolucional do zero; usar descritores locais clássicos, como o SIFT, com casamento de pontos (LOWE, 2004); usar recuperação de imagens por descritores profundos, como nos trabalhos de reconhecimento de pontos turísticos (NOH et al., 2017; WEYAND et al., 2020); e usar uma interface de reconhecimento de imagens na nuvem. Treinar do zero foi descartado porque exige dados na escala do ImageNet, que tem cerca de 1,28 milhão de imagens. A nuvem foi descartada por depender de conexão e de serviço pago.

Os descritores locais e a recuperação de imagens continuam viáveis, e a recuperação tem uma vantagem real: permite incluir novas obras sem treinar de novo. Foram deixados para trabalhos futuros porque a classificação com transferência de aprendizado é mais simples de implementar, avaliar e explicar em um primeiro protótipo.

## Decisão

Usaremos aprendizado por transferência: uma rede convolucional pré-treinada no ImageNet, com os pesos congelados, mais uma camada linear treinada para as quatro obras. Para o protótipo móvel, usaremos a **EfficientNet-B0**. As subseções abaixo justificam cada escolha. Cada uma termina com seu grau de fundamentação: *literatura*, *convenção*, *arbitrária com verificação empírica* ou *arbitrária*.

### 1. Aprendizado por transferência

Redes treinadas no ImageNet aprendem, nas primeiras camadas, características gerais (bordas, texturas, formas) que servem para outras tarefas de visão (YOSINSKI et al., 2014). Essas características, usadas diretamente com um classificador simples, já formam uma base forte para tarefas novas (RAZAVIAN et al., 2014; DONAHUE et al., 2014). Além disso, redes com melhor desempenho no ImageNet tendem a transferir melhor (KORNBLITH; SHLENS; LE, 2019). Pan e Yang (2010) fazem uma revisão geral da técnica.

Com 170 fotos, essa é a única abordagem de redes profundas viável sem coletar muito mais dados. **Fundamentação:** literatura.

### 2. Rede base congelada e treinamento só da camada final

Os pesos da rede base não são alterados. Só a nova camada linear é treinada, com 5.124 pesos (8.196 na ResNet-50), em vez de milhões. Com tão poucas fotos, ajustar a rede inteira aumentaria o risco de sobreajuste. A avaliação por camada linear é o protocolo padrão para medir transferência (KORNBLITH; SHLENS; LE, 2019). Além disso, o ajuste fino completo pode distorcer as características pré-treinadas e piorar o desempenho em fotos diferentes das de treino (KUMAR et al., 2022). A rede base fica em modo de avaliação para que as estatísticas da normalização em lote não sejam recalculadas com lotes pequenos, que dariam estimativas instáveis (IOFFE; SZEGEDY, 2015).

O ajuste fino não foi testado. Portanto, não se pode afirmar que seria pior, apenas que não foi necessário, já que a camada linear sozinha chegou a 99–100% de acurácia. **Fundamentação:** literatura.

### 3. Python, PyTorch e Google Colab

O PyTorch (PASZKE et al., 2019) foi escolhido porque oferece pesos pré-treinados no ImageNet para as quatro redes comparadas: a biblioteca torchvision tem três delas (MARCEL; RODRIGUEZ, 2010) e a biblioteca timm tem a MobileNetV4 (WIGHTMAN, 2019). O Google Colab oferece GPU gratuita e um ambiente reproduzível em caderno (BISONG, 2019).

A escolha é em parte de conveniência. O TensorFlow (ABADI et al., 2016) faria o mesmo trabalho e tem histórico mais longo de implantação em Android. A justificativa é a disponibilidade dos modelos e a familiaridade, não uma superioridade técnica. **Fundamentação:** convenção, com parte arbitrária.

### 4. As quatro redes candidatas

Cada rede representa uma referência diferente. A ResNet-50 é a referência clássica de rede grande em estudos de transferência (HE et al., 2016). A MobileNetV2 era o plano original e é a referência para dispositivos móveis (SANDLER et al., 2018). A EfficientNet-B0 equilibra profundidade, largura e resolução para obter mais acurácia por parâmetro (TAN; LE, 2019). A MobileNetV4 é a geração atual, projetada para o hardware dos celulares (QIN et al., 2024). Os critérios de inclusão foram: ter pesos do ImageNet disponíveis, ter tamanho compatível com celular e cobrir uma referência grande e três redes móveis. Canziani, Paszke e Culurciello (2016) apoiam essa comparação entre acurácia e custo computacional.

O conjunto de quatro redes e as variantes escolhidas são arbitrários. A MobileNetV4 de tamanho médio, por exemplo, foi treinada em 256 pixels e é avaliada aqui em 224 para igualar as demais. Os transformadores visuais (DOSOVITSKIY et al., 2021), a ConvNeXt (LIU et al., 2022) e as características do DINOv2 (OQUAB et al., 2023) ficaram de fora por serem maiores ou menos adequados a celulares, e são candidatos para trabalhos futuros. **Fundamentação:** literatura para cada rede, arbitrária para a composição do conjunto.

### 5. Conjunto de dados e rotulagem

Das 189 imagens recebidas, 170 foram mantidas: 64 da *Escultura para o Rio*, 37 de *O Passante*, 38 do *Retângulo Vazado* e 31 da obra de Amilcar de Castro. As outras 19 foram excluídas por não mostrarem uma escultura do conjunto: recortes de jornal, documentos, placas, vistas de rua sem a obra e outras imagens. A rotulagem foi manual, feita pelo autor a partir do horário de captura, do contexto de cada sessão de fotos e da confirmação das autorias. Gebru et al. (2021) propõem um modelo para documentar conjuntos de dados que pode orientar esta descrição. Northcutt, Athalye e Mueller (2021) mostram que erros de rótulo são comuns mesmo em bases conhecidas, o que justifica a conferência manual.

As classes estão desbalanceadas (64 contra 31 fotos), e nenhuma correção foi aplicada. A alternativa seria dar pesos diferentes às classes na função de perda. As fotos também se agrupam em sessões de visita, o que afeta a avaliação (ver item 10). **Fundamentação:** convenção, com critérios de exclusão explícitos.

### 6. Pré-processamento e aumento de dados

A orientação das fotos é corrigida pelos metadados EXIF, porque celulares gravam muitas fotos giradas; trata-se de uma necessidade técnica. Na avaliação, cada imagem é redimensionada para 256 pixels, recortada no centro em 224 e normalizada com a média e o desvio-padrão do ImageNet. Esse é o pré-processamento com que os pesos foram treinados, e mantê-lo é uma questão de compatibilidade (KRIZHEVSKY; SUTSKEVER; HINTON, 2012; HE et al., 2016).

No treino, usam-se recortes aleatórios de tamanho e proporção variados (SZEGEDY et al., 2015) e espelhamento horizontal (KRIZHEVSKY; SUTSKEVER; HINTON, 2012), técnicas revisadas por Shorten e Khoshgoftaar (2019). A escala do recorte foi limitada a 70–100% da imagem, contra 8–100% no trabalho original, para que a escultura não saia do quadro. Esse limite é arbitrário. Touvron et al. (2019) discutem o efeito dessa diferença entre treino e teste. O espelhamento é discutível, porque a imagem espelhada de uma escultura assimétrica não corresponde a nenhuma vista real. **Fundamentação:** compatibilidade e literatura, com escala arbitrária.

### 7. Função de perda e otimizador Adam

A função de perda é a entropia cruzada, que corresponde à máxima verossimilhança na classificação com várias classes (GOODFELLOW; BENGIO; COURVILLE, 2016). O otimizador é o Adam, escolhido por funcionar bem com pouco ajuste de parâmetros (KINGMA; BA, 2015). Como a rede base está congelada, o problema equivale a uma regressão logística sobre as características extraídas, que é convexa. Nesse caso, a escolha do otimizador influencia pouco o resultado final. Kornblith, Shlens e Le (2019), por exemplo, usaram o L-BFGS.

Wilson et al. (2017) mostram que métodos adaptativos como o Adam podem generalizar pior que o gradiente descendente com momento em redes profundas. Esse efeito é menos relevante quando só uma camada linear é treinada. **Fundamentação:** convenção.

### 8. Taxa de aprendizado de 0,001

O valor 0,001 é o padrão sugerido no próprio artigo do Adam (KINGMA; BA, 2015). Bengio (2012) aponta a taxa de aprendizado como o hiperparâmetro mais importante do treinamento, e ela não foi ajustada neste trabalho. As curvas de aprendizado mostram convergência estável, o que indica que o valor é adequado, mas não que seja o melhor.

Um teste de faixa de taxas de aprendizado (SMITH, 2017), ou uma busca entre 0,0001 e 0,01, transformaria essa escolha em evidência. **Fundamentação:** convenção, verificada pelas curvas de aprendizado.

### 9. Lote de 32 imagens e 20 épocas

O tamanho de lote 32 é citado como bom valor padrão por Bengio (2012). Masters e Luschi (2018) mostram que lotes pequenos, entre 2 e 32, tendem a generalizar melhor. Com 136 fotos de treino, cada época tem cerca de 5 atualizações de pesos.

Nenhuma fonte define o número de épocas para um caso como este; o valor de 20 é arbitrário. Ele é sustentado pelas curvas de aprendizado, que estabilizam antes da vigésima época, e pela literatura sobre parada antecipada (PRECHELT, 1998). Ao todo, são cerca de 100 atualizações de pesos. Não foram usados decaimento de pesos nem variação da taxa de aprendizado, por simplicidade. **Fundamentação:** arbitrária com verificação empírica.

### 10. Divisão estratificada 80/20 com três sementes

As fotos foram divididas em 80% para treino (136) e 20% para validação (34). A divisão é estratificada, mantendo a proporção de cada obra nos dois grupos (KOHAVI, 1995). A proporção 80/20 é uma convenção, sem justificativa teórica. Com 34 fotos de validação, cada foto vale 2,9 pontos percentuais de acurácia. Para conjuntos pequenos, Kohavi (1995) e Raschka (2018) recomendam a validação cruzada estratificada em k partes, que foi preterida por simplicidade. A divisão foi repetida com três sementes aleatórias, uma forma de validação repetida (RASCHKA, 2018), porque o resultado varia com a semente (BOUTHILLIER et al., 2021). O número três é arbitrário.

A acurácia relatada é a da última época, e não a da melhor, porque escolher a melhor época pela validação inflaria o resultado (CAWLEY; TALBOT, 2010). Há duas limitações. Primeiro, não existe um conjunto de teste independente: a mesma validação serviu para medir e para escolher a rede (CAWLEY; TALBOT, 2010). Segundo, fotos da mesma sessão de visita aparecem no treino e na validação, o que torna o resultado otimista (KAPOOR; NARAYANAN, 2023). Separar as fotos por sessão corrigiria esse vazamento. **Fundamentação:** convenção, com número de sementes arbitrário.

### 11. Métricas e escolha da EfficientNet-B0

| Rede | Acurácia média | Tamanho | Tempo por imagem (GPU T4) | Perda final na validação | Fotos novas acertadas |
|---|---|---|---|---|---|
| ResNet-50 | 100% | 94,4 MB | 6,1 ms | 0,118 | 7 de 8 |
| MobileNetV2 | 99,0% | 9,2 MB | 5,2 ms | 0,123 | 7 de 8 |
| EfficientNet-B0 | 100% | 16,4 MB | 8,3 ms | 0,060 | 8 de 8 |
| MobileNetV4 | 99,0% | 34,2 MB | 9,6 ms | 0,053 | 8 de 8 |

A diferença de acurácia entre as redes é de uma única foto em 102 previsões, o que não é estatisticamente significativo. O teste de McNemar (DIETTERICH, 1998) mostraria isso formalmente. Como a acurácia empata, a decisão usa como critérios o tamanho, a perda na validação e o teste com 8 fotos novas. A EfficientNet-B0 é a única rede com 100% na validação, perda baixa, acerto das 8 fotos novas e tamanho compatível com celular. A MobileNetV2 fica como alternativa caso o tamanho venha a ser o critério principal.

Os pesos desses critérios foram definidos depois de ver os resultados. Além disso, o tempo foi medido em GPU, e não em celular; ele serve para comparar as redes entre si, mas não prevê o tempo no aparelho (IGNATOV et al., 2018). **Fundamentação:** arbitrária com verificação empírica.

### 12. Limiar de confiança de 0,60

No protótipo, uma resposta com probabilidade abaixo de 0,60 é marcada como incerta. Usar a maior probabilidade da saída para detectar erros é a abordagem de referência da área (HENDRYCKS; GIMPEL, 2017). No teste com fotos novas, o limiar sinalizou os dois erros cometidos e também três respostas corretas.

O valor 0,60 é arbitrário. As probabilidades de redes profundas não são bem calibradas (GUO et al., 2017), e a forma adequada de escolher o limiar é uma curva de risco por cobertura na validação (GEIFMAN; EL-YANIV, 2017). Uma foto de obra fora do catálogo também receberá um dos quatro rótulos; esse é o problema do reconhecimento em conjunto aberto (SCHEIRER et al., 2013). **Fundamentação:** literatura para o método, arbitrária para o valor.

### Resumo das escolhas arbitrárias

| Grau de fundamentação | Escolhas |
|---|---|
| Arbitrária | conjunto de quatro redes; escala do recorte (70–100%); ausência de decaimento de pesos e de variação da taxa; três sementes; pesos dos critérios de escolha; limiar de 0,60 |
| Arbitrária com verificação empírica | 20 épocas (curvas de aprendizado); escolha da EfficientNet-B0 (validação e fotos novas) |
| Convenção | Adam; taxa de 0,001; lote de 32; divisão 80/20; espelhamento horizontal; PyTorch |
| Literatura | transferência de aprendizado; rede base congelada; pré-processamento do ImageNet; entropia cruzada |

## Consequências

O modelo é leve (16,4 MB), treina em poucos minutos e reconhece as quatro obras com acurácia próxima de 100% na validação e de 8 em 8 em fotos novas. Em troca, o classificador fica preso às quatro obras: incluir outra exige treinar de novo a camada final, o que é rápido, mas necessário. O modelo também herda os vieses do ImageNet e confunde, de vez em quando, a *Escultura para o Rio* com *O Passante*, duas obras verticais de formas alongadas.

Os resultados são provavelmente otimistas, por três motivos: a validação tem só 34 fotos, não há conjunto de teste independente e há vazamento entre sessões de fotos. A implantação no celular exigirá converter o modelo do PyTorch para um formato móvel, o que será tema de outro ADR. Se a medição de tempo em um celular real mudar a ordem das redes, este registro será substituído por um novo.

## Conformidade

A conformidade será verificada por funções de aptidão automatizadas (RICHARDS; FORD, 2025), adicionadas aos testes do repositório. São elas: um teste que confirma que só a camada final tem pesos treináveis, com 4 × (d + 1) parâmetros; um teste que confirma que a divisão mantém a proporção de cada obra; e uma verificação de que o modelo exportado tem menos de 20 MB e acurácia mínima de 95% em um conjunto de teste fixo.

Há uma inconsistência a corrigir: o script `src/train.py` usa 10 épocas por padrão, enquanto o caderno do Colab usa 20. O padrão do script deve passar a 20. As mudanças nos hiperparâmetros serão revisadas manualmente nas reuniões de orientação, que acontecem uma ou duas vezes por semana.

## Notas

- **Autor:** João Victor Vidal Barbosa.
- **Orientadora:** Profa. Aline Rayane de Souza Oliveira.
- **Programa:** Programa Institucional de Iniciação Tecnológica 2026/2027, Universidade Presbiteriana Mackenzie.
- **Criado em:** 15 dez. 2026.
- **Aprovado por:** pendente.
- **Última modificação:** 15 dez. 2026.
- **Evidências:** caderno `notebooks/artepublica_colab.ipynb`; resultados em `docs/report/results/`; relatório em `docs/report/relatorio.md`.
- **Uso de IA:** o código, os textos e este registro foram elaborados com o auxílio de um assistente de IA (Claude Code), sob revisão do autor.
- **Referências:** devem ser conferidas nas fontes originais antes da citação em trabalhos formais.

## Referências

ABADI, M. et al. TensorFlow: a system for large-scale machine learning. In: USENIX SYMPOSIUM ON OPERATING SYSTEMS DESIGN AND IMPLEMENTATION, 12., 2016, Savannah. *Proceedings* [...]. Berkeley: USENIX, 2016. p. 265-283.

BENGIO, Y. Practical recommendations for gradient-based training of deep architectures. In: MONTAVON, G.; ORR, G. B.; MÜLLER, K.-R. (ed.). *Neural networks: tricks of the trade*. 2. ed. Berlin: Springer, 2012. p. 437-478. arXiv:1206.5533.

BISONG, E. Google Colaboratory. In: BISONG, E. *Building machine learning and deep learning models on Google Cloud Platform*. Berkeley: Apress, 2019. p. 59-64.

BOUTHILLIER, X. et al. Accounting for variance in machine learning benchmarks. In: CONFERENCE ON MACHINE LEARNING AND SYSTEMS, 2021. *Proceedings* [...]. 2021. arXiv:2103.03098.

CANZIANI, A.; PASZKE, A.; CULURCIELLO, E. An analysis of deep neural network models for practical applications. *arXiv*, 2016. arXiv:1605.07678.

CAWLEY, G. C.; TALBOT, N. L. C. On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, v. 11, p. 2079-2107, 2010.

DIETTERICH, T. G. Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation*, v. 10, n. 7, p. 1895-1923, 1998.

DONAHUE, J. et al. DeCAF: a deep convolutional activation feature for generic visual recognition. In: INTERNATIONAL CONFERENCE ON MACHINE LEARNING, 31., 2014. *Proceedings* [...]. 2014. arXiv:1310.1531.

DOSOVITSKIY, A. et al. An image is worth 16x16 words: transformers for image recognition at scale. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS, 2021. arXiv:2010.11929.

GEBRU, T. et al. Datasheets for datasets. *Communications of the ACM*, v. 64, n. 12, p. 86-92, 2021. arXiv:1803.09010.

GEIFMAN, Y.; EL-YANIV, R. Selective classification for deep neural networks. In: ADVANCES IN NEURAL INFORMATION PROCESSING SYSTEMS, 30., 2017. arXiv:1705.08500.

GOODFELLOW, I.; BENGIO, Y.; COURVILLE, A. *Deep learning*. Cambridge: MIT Press, 2016. Disponível em: https://www.deeplearningbook.org.

GUO, C. et al. On calibration of modern neural networks. In: INTERNATIONAL CONFERENCE ON MACHINE LEARNING, 34., 2017. arXiv:1706.04599.

HE, K. et al. Deep residual learning for image recognition. In: IEEE CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION, 2016. p. 770-778. arXiv:1512.03385.

HENDRYCKS, D.; GIMPEL, K. A baseline for detecting misclassified and out-of-distribution examples in neural networks. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS, 2017. arXiv:1610.02136.

IGNATOV, A. et al. AI Benchmark: running deep neural networks on Android smartphones. In: EUROPEAN CONFERENCE ON COMPUTER VISION WORKSHOPS, 2018. arXiv:1810.01109.

IOFFE, S.; SZEGEDY, C. Batch normalization: accelerating deep network training by reducing internal covariate shift. In: INTERNATIONAL CONFERENCE ON MACHINE LEARNING, 32., 2015. arXiv:1502.03167.

KAPOOR, S.; NARAYANAN, A. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, v. 4, n. 9, 2023. arXiv:2207.07048.

KINGMA, D. P.; BA, J. Adam: a method for stochastic optimization. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS, 2015. arXiv:1412.6980.

KOHAVI, R. A study of cross-validation and bootstrap for accuracy estimation and model selection. In: INTERNATIONAL JOINT CONFERENCE ON ARTIFICIAL INTELLIGENCE, 14., 1995. p. 1137-1143.

KORNBLITH, S.; SHLENS, J.; LE, Q. V. Do better ImageNet models transfer better? In: IEEE/CVF CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION, 2019. p. 2661-2671. arXiv:1805.08974.

KRIZHEVSKY, A.; SUTSKEVER, I.; HINTON, G. E. ImageNet classification with deep convolutional neural networks. In: ADVANCES IN NEURAL INFORMATION PROCESSING SYSTEMS, 25., 2012. p. 1097-1105.

KUMAR, A. et al. Fine-tuning can distort pretrained features and underperform out-of-distribution. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS, 2022. arXiv:2202.10054.

LIU, Z. et al. A ConvNet for the 2020s. In: IEEE/CVF CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION, 2022. arXiv:2201.03545.

LOWE, D. G. Distinctive image features from scale-invariant keypoints. *International Journal of Computer Vision*, v. 60, n. 2, p. 91-110, 2004.

MARCEL, S.; RODRIGUEZ, Y. Torchvision the machine-vision package of Torch. In: ACM INTERNATIONAL CONFERENCE ON MULTIMEDIA, 18., 2010. p. 1485-1488.

MASTERS, D.; LUSCHI, C. Revisiting small batch training for deep neural networks. *arXiv*, 2018. arXiv:1804.07612.

NOH, H. et al. Large-scale image retrieval with attentive deep local features. In: IEEE INTERNATIONAL CONFERENCE ON COMPUTER VISION, 2017. arXiv:1612.06321.

NORTHCUTT, C. G.; ATHALYE, A.; MUELLER, J. Pervasive label errors in test sets destabilize machine learning benchmarks. In: NEURIPS DATASETS AND BENCHMARKS TRACK, 2021. arXiv:2103.14749.

NYGARD, M. *Documenting architecture decisions*. Cognitect, 2011. Disponível em: https://www.cognitect.com/blog/2011/11/15/documenting-architecture-decisions.

OQUAB, M. et al. DINOv2: learning robust visual features without supervision. *Transactions on Machine Learning Research*, 2024. arXiv:2304.07193.

PAN, S. J.; YANG, Q. A survey on transfer learning. *IEEE Transactions on Knowledge and Data Engineering*, v. 22, n. 10, p. 1345-1359, 2010.

PASZKE, A. et al. PyTorch: an imperative style, high-performance deep learning library. In: ADVANCES IN NEURAL INFORMATION PROCESSING SYSTEMS, 32., 2019. arXiv:1912.01703.

PRECHELT, L. Early stopping: but when? In: ORR, G. B.; MÜLLER, K.-R. (ed.). *Neural networks: tricks of the trade*. Berlin: Springer, 1998. p. 55-69.

QIN, D. et al. MobileNetV4: universal models for the mobile ecosystem. In: EUROPEAN CONFERENCE ON COMPUTER VISION, 2024. arXiv:2404.10518.

RASCHKA, S. Model evaluation, model selection, and algorithm selection in machine learning. *arXiv*, 2018. arXiv:1811.12808.

RAZAVIAN, A. S. et al. CNN features off-the-shelf: an astounding baseline for recognition. In: IEEE CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION WORKSHOPS, 2014. arXiv:1403.6382.

RICHARDS, M.; FORD, N. *Fundamentos da arquitetura de software*: uma abordagem moderna de engenharia. 2. ed. Tradução de Aldir Coelho Corrêa da Silva. São Paulo: Novatec, 2025. Cap. 21.

SANDLER, M. et al. MobileNetV2: inverted residuals and linear bottlenecks. In: IEEE/CVF CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION, 2018. arXiv:1801.04381.

SCHEIRER, W. J. et al. Toward open set recognition. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, v. 35, n. 7, p. 1757-1772, 2013.

SHORTEN, C.; KHOSHGOFTAAR, T. M. A survey on image data augmentation for deep learning. *Journal of Big Data*, v. 6, n. 60, 2019.

SMITH, L. N. Cyclical learning rates for training neural networks. In: IEEE WINTER CONFERENCE ON APPLICATIONS OF COMPUTER VISION, 2017. arXiv:1506.01186.

SZEGEDY, C. et al. Going deeper with convolutions. In: IEEE CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION, 2015. arXiv:1409.4842.

TAN, M.; LE, Q. V. EfficientNet: rethinking model scaling for convolutional neural networks. In: INTERNATIONAL CONFERENCE ON MACHINE LEARNING, 36., 2019. arXiv:1905.11946.

TOUVRON, H. et al. Fixing the train-test resolution discrepancy. In: ADVANCES IN NEURAL INFORMATION PROCESSING SYSTEMS, 32., 2019. arXiv:1906.06423.

WEYAND, T. et al. Google Landmarks Dataset v2: a large-scale benchmark for instance-level recognition and retrieval. In: IEEE/CVF CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION, 2020. arXiv:2004.01804.

WIGHTMAN, R. *PyTorch Image Models*. GitHub, 2019. Disponível em: https://github.com/huggingface/pytorch-image-models.

WILSON, A. C. et al. The marginal value of adaptive gradient methods in machine learning. In: ADVANCES IN NEURAL INFORMATION PROCESSING SYSTEMS, 30., 2017. arXiv:1705.08292.

YOSINSKI, J. et al. How transferable are features in deep neural networks? In: ADVANCES IN NEURAL INFORMATION PROCESSING SYSTEMS, 27., 2014. arXiv:1411.1792.
