# Upscaling ajuda a CNN? Classificação de imagens do CIFAR-10 com OpenCV

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kaneko23/Processamento-de-Imagens---Trabalho-Final-M3/blob/main/Trabalho_Final_CIFAR10_final.ipynb)

**Projeto Final M3 · Processamento de Imagens**
Ciência da Computação · UNIVALI · Prof. Felipe Viel
**Autor:** Kauê Patrick de Brito · dezembro de 2026

**Entregáveis:** [Notebook (Colab)](Trabalho_Final_CIFAR10_final.ipynb) · [Relatório (PDF)](Relatorio.pdf) · [Slides (PDF)](Slides.pdf)

Uma CNN treinada do zero no CIFAR-10, em quatro versões que só mudam a imagem de entrada: a original 32×32 e três versões ampliadas para 64×64 com a OpenCV. Os quatro modelos passaram da meta de 80% no teste (**85,36% a 85,90%**), mas o upscaling não trouxe ganho real: no máximo **+0,13 ponto percentual**, com um treino cerca de **2,6× mais lento**.

---

## Resultados

| Entrada da CNN | Acurácia de teste | Δ vs. original | Melhor acurácia de validação | Tempo de treino (GPU T4) |
|---|---:|---:|---:|---:|
| Original 32×32 | 85,77% | — | 86,18% | 5,8 min |
| Bicúbica 64×64 | 85,88% | +0,11 p.p. | **86,86%** | 15,4 min |
| OpenCV FSRCNN 64×64 | 85,36% | −0,41 p.p. | 86,52% | 15,4 min |
| OpenCV FSRCNN + bilateral 64×64 | **85,90%** | +0,13 p.p. | 86,78% | 15,0 min |

Teste oficial com 10.000 imagens. Acertos, perda e épocas de cada modelo estão em [`resultados.csv`](resultados.csv).

- **Meta atingida:** os quatro modelos passaram de 80% no teste.
- **O upscaling não cria informação:** a imagem ampliada fica maior e mais suave, mas não mais detalhada. As três versões ampliadas ficaram a no máximo 0,41 p.p. do original, dentro da variação de um treino (cerca de 0,5 p.p.).
- **Custo maior:** 64×64 tem 4× mais pixels, e o treino levou cerca de 2,6× mais tempo.
- **O filtro bilateral ajudou o FSRCNN:** +0,54 p.p. (de 85,36% para 85,90%), suavizando o ruído sem borrar as bordas.
- **Treinar mais pesou mais:** com 40 épocas em vez de 20, o modelo original foi de 82,68% para 85,77% (+3,09 p.p.).

![Acurácia e perda na validação dos quatro modelos](figuras/curvas_validacao.png)

*Acurácia e perda na validação ao longo das 40 épocas: as quatro versões convergem para perto de 86%.*

---

## Como funciona

```mermaid
flowchart LR
    A["CIFAR-10<br/>60.000 imagens 32×32<br/>10 classes"] --> B["Divisão<br/>45.000 treino · 5.000 validação<br/>10.000 teste oficial"]
    B --> C1["Original<br/>32×32"]
    B --> C2["Bicúbica<br/>64×64"]
    B --> C3["FSRCNN<br/>64×64"]
    B --> C4["FSRCNN + bilateral<br/>64×64"]
    C1 & C2 & C3 & C4 --> D["Mesma CNN<br/>treinada do zero"]
    D --> E["Teste<br/>acurácia ≥ 80%"]
    E --> F["Inferência<br/>com qualquer imagem"]
```

### 1. Dados

- **CIFAR-10** (`tf.keras.datasets.cifar10`): 60.000 imagens coloridas de 32×32 em 10 classes: avião, automóvel, pássaro, gato, cervo, cachorro, sapo, cavalo, navio e caminhão.
- A base já vem separada (50.000 de treino e 10.000 de teste), então a divisão oficial foi mantida. O teste só é usado na avaliação final.
- Do treino, 5.000 imagens (10% de cada classe, semente 42) formam a **validação**, usada para acompanhar o treino e escolher o melhor modelo. A divisão é a mesma nos quatro experimentos.

### 2. Upscaling com o `dnn_superres` da OpenCV

O upscaling segue o [tutorial da OpenCV](https://docs.opencv.org/4.x/d5/d29/tutorial_dnn_superres_upscale_image_single.html) indicado no enunciado:

```python
sr = cv2.dnn_superres.DnnSuperResImpl_create()
sr.readModel("FSRCNN_x2.pb")
sr.setModel("fsrcnn", 2)
img64 = sr.upsample(img32_bgr)   # a OpenCV trabalha em BGR: converte de RGB antes e volta depois
```

- **Modelo FSRCNN ×2 (de 32 para 64 pixels):** o enunciado alerta para não aumentar demais as imagens, e 64×64 já tem 4× mais pixels.
- **Por que não o EDSR:** ele tem a melhor qualidade entre os modelos do tutorial, mas leva de 0,3 a 0,4 s por imagem, o que dá de 5 a 7 horas para as 60.000 imagens. O FSRCNN leva cerca de 1 ms por imagem. O EDSR foi usado só na figura de comparação abaixo.
- **Bicúbica como referência:** `cv2.resize` com `INTER_CUBIC` amplia para o mesmo tamanho, sem rede neural.

![Comparação 4× entre bicúbica, FSRCNN e EDSR](figuras/comparacao_4x_edsr.png)

*Ampliação 4× só para comparar (nos experimentos foi 2×). Mesmo o EDSR deixa a imagem maior e mais suave, mas não cria detalhes que não existem em 32×32.*

### 3. Filtros da OpenCV (item 1 do enunciado)

Os filtros clássicos foram comparados sobre a imagem já ampliada:

| Filtro | Efeito | Decisão |
|---|---|---|
| Gaussiano e mediana | removem ruído, mas borram a imagem | descartados |
| **Bilateral** — `cv2.bilateralFilter(img, 5, 30, 30)` | suaviza o ruído e os artefatos do upscaling preservando as bordas | **escolhido (experimento 4)** |
| Nitidez (unsharp mask) | realça bordas, mas cria halos e amplifica o ruído | descartado: numa rodada preliminar, derrubou a bicúbica de 80,66% para 78,52% |
| CLAHE | realça o contraste, mas altera as cores | descartado: a cor é uma pista importante no CIFAR-10 |

O bilateral calcula cada pixel como uma média dos vizinhos ponderada pela distância **e pela semelhança de cor**. Por isso remove o ruído sem borrar as bordas do objeto, que são justamente o que a CNN usa para reconhecer a forma. Também foi aplicada a normalização ÷255 (pixels entre 0 e 1), que estabiliza o treino.

![Efeito de cada filtro sobre a imagem ampliada](figuras/filtros_opencv.png)

### 4. Arquitetura da CNN

A mesma rede nos quatro experimentos; só muda o tamanho da entrada.

```text
Entrada (32×32 ou 64×64)
→ Rescaling ÷255 → RandomFlip horizontal + RandomTranslation 10%   (aumento de dados, só no treino)
→ 3 blocos: [Conv2D 3×3 → BatchNorm → ReLU] ×2 → MaxPool 2×2 → Dropout
     filtros: 32, 64 e 128 · dropout: 0,2, 0,3 e 0,4
→ GlobalAveragePooling → Dense(10, softmax)
```

O GlobalAveragePooling mantém o mesmo número de parâmetros em 32×32 e em 64×64, o que deixa a comparação justa.

### 5. Treinamento

| Configuração | Valor |
|---|---|
| Hardware | GPU NVIDIA T4 do Google Colab, precisão mista (float16) |
| Otimizador | Adam, taxa de aprendizado 0,001 |
| Perda | `sparse_categorical_crossentropy` |
| Lote e épocas | 128 imagens, até 40 épocas |
| Taxa de aprendizado | `ReduceLROnPlateau`: cai pela metade após 3 épocas sem melhora (mínimo 1e-5) |
| Parada | `EarlyStopping`: paciência de 10 épocas, restaura os pesos com menor perda de validação |
| Semente | 42: mesma divisão e mesma inicialização em todos os experimentos |

### 6. Erros por classe

![Matriz de confusão do modelo Bicúbica 64×64](figuras/matriz_confusao.png)

O erro mais comum é gato confundido com cachorro (125 imagens). Caminhão (94,4%) e sapo (93,5%) são as classes com mais acertos; gato (69,4%) é a mais difícil.

### 7. Inferência

- O modelo usado na demonstração é o **Bicúbica 64×64**, escolhido pela maior acurácia de **validação** (86,86%), e não pelo teste, para que o teste continue sendo uma medida imparcial.
- O notebook mostra a imagem junto com a classe prevista, o top 3 e a acurácia de teste do modelo.
- **Fotos reais** passam pelo mesmo caminho: recorte central, redução para 32×32 com `INTER_AREA`, upscaling bicúbico para 64×64 e classificação em CPU. Uma foto de carro enviada inteira foi classificada como avião (71%): em 32×32, o céu e o aerofólio lembram uma asa. Recortada no carro, virou automóvel (85%).
- **Extra:** a seção 11.2 captura uma foto pela câmera do navegador (`getUserMedia` em JavaScript) e classifica do mesmo jeito.

![Amostra de previsões no teste](figuras/grade_previsoes.png)

*Amostra do teste com o modelo Bicúbica 64×64: acertos em verde, erros em vermelho.*

---

## Como rodar

### Notebook completo (cerca de 1 hora na GPU)

1. Abra o notebook no Colab pelo botão **Abrir no Colab** no topo desta página.
2. Vá em **Ambiente de execução → Alterar o tipo de ambiente de execução** e escolha **GPU T4**.
3. Rode a seção 0, que instala o `opencv-contrib-python<5` (o pacote que traz o `dnn_superres`). Se ela pedir, reinicie a sessão.
4. Vá em **Ambiente de execução → Executar tudo**. Os quatro treinos levam cerca de 52 minutos no T4.
5. A seção 12 gera o `projeto_cifar10_final.zip`, com os modelos, as figuras e o `resultados.csv`.

### Só a demonstração, sem treinar (CPU basta)

1. Baixe o modelo [`modelos/Bicúbica_64x64.keras`](modelos/Bic%C3%BAbica_64x64.keras) deste repositório.
2. Abra o notebook no Colab e rode só a célula da seção 11.3.
3. Ela pede o arquivo do modelo e, em seguida, a imagem que você quer classificar (JPG ou PNG). Para testar outra imagem, rode a célula de novo.

---

## Estrutura do repositório

```text
├── README.md
├── Trabalho_Final_CIFAR10_final.ipynb   notebook completo (Google Colab)
├── Relatorio.pdf                         relatório acadêmico
├── Slides.pdf                            slides da apresentação
├── resultados.csv                        acurácia, acertos, perda, épocas e tempo dos 4 modelos
├── modelos/
│   └── Bicúbica_64x64.keras              modelo usado na inferência (cerca de 6 MB)
└── figuras/                              figuras geradas pelo notebook
    ├── comparacao_visual.png             original × bicúbica × FSRCNN (2×)
    ├── comparacao_4x_edsr.png            bicúbica × FSRCNN × EDSR (4×)
    ├── filtros_opencv.png                efeito de cada filtro
    ├── curvas_validacao.png              acurácia e perda na validação
    ├── matriz_confusao.png               matriz de confusão
    └── grade_previsoes.png               amostra de previsões no teste
```

## Checklist do enunciado

| Enunciado | Onde está no notebook |
|---|---|
| Python no Google Colab | todo o notebook |
| 1. Filtros e pré-processamentos com OpenCV, ao menos um justificado | seções 5.3 (bilateral) e 6 (normalização ÷255) |
| 2. CNN para classificar um dos datasets (CIFAR-10) | seções 6 e 7 |
| 3. Upscaling com a OpenCV (`dnn_superres`) e comparação sem × com | seções 5, 5.1, 5.2 e 8 |
| 4. Divisão dos dados | seção 4 (divisão oficial + 5.000 imagens de validação) |
| 5. Acurácia de teste | seção 8 |
| Acurácia de teste ≥ 80% | seção 8 (85,36% a 85,90%) |
| Exibir a imagem da inferência junto com a acurácia | seção 11 |
| Treinamento em GPU | seção 1 (GPU T4) |
| Extra: inferência com a câmera | seção 11.2 |

## Tecnologias

Python 3 · TensorFlow / Keras 3 · OpenCV (`opencv-contrib-python`, módulo `dnn_superres`) · NumPy · pandas · Matplotlib · scikit-learn · Google Colab (GPU T4)

## Referências

- KRIZHEVSKY, A. *Learning Multiple Layers of Features from Tiny Images*. University of Toronto, 2009. Base CIFAR-10: <https://www.cs.toronto.edu/~kriz/cifar.html>
- OPENCV. *Upscaling images: single-output* (tutorial do módulo `dnn_superres`). <https://docs.opencv.org/4.x/d5/d29/tutorial_dnn_superres_upscale_image_single.html>
- DONG, C.; LOY, C. C.; TANG, X. *Accelerating the Super-Resolution Convolutional Neural Network*. ECCV, 2016 (FSRCNN). Modelo usado: <https://github.com/Saafke/FSRCNN_Tensorflow>
- LIM, B. et al. *Enhanced Deep Residual Networks for Single Image Super-Resolution*. CVPR Workshops, 2017 (EDSR).
- TOMASI, C.; MANDUCHI, R. *Bilateral Filtering for Gray and Color Images*. ICCV, 1998.
- KERAS. *CIFAR10 small images classification dataset* e *Callbacks API*. <https://keras.io/api/datasets/cifar10/> · <https://keras.io/api/callbacks/>
