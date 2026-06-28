# Segmentação Semântica de Imagens de Satélite com Transfer Learning — LoveDA

Projeto de segmentação semântica pixel a pixel em imagens de satélite RGB usando **U-Net com encoder ResNet34 pré-treinado no ImageNet** (Transfer Learning). Dois notebooks comparam variações do pipeline, incluindo o uso de **tiling (fatiamento 4×)** para ampliar artificialmente o conjunto de treino.

---

## Dataset — LoveDA

**LoveDA** (Land-cover cOVEr Domain Adaptive semantic segmentation) é um benchmark público de segmentação de cobertura do solo a partir de imagens de satélite de alta resolução (~0,3 m/pixel), capturadas sobre cidades chinesas (Nanjing, Changzhou e Wuhan). Disponível no Zenodo: `https://zenodo.org/records/5706578`.

O dataset possui três splits: `Train`, `Val` e `Test`. O split `Test` oficial não tem máscaras públicas (usado em competição), por isso ambos os notebooks trabalham com o split `Val` (1 669 imagens rotuladas) e o re-dividem manualmente.

### Classes

| ID | Classe | Cor |
|----|--------|-----|
| 0 | Sem dado (ignorado) | Preto |
| 1 | Fundo | Cinza |
| **2** | **Construção** | Vermelho |
| **3** | **Estrada** | Amarelo |
| 4 | Água | Azul |
| 5 | Solo exposto | Marrom |
| **6** | **Floresta/Vegetação** | Verde |
| 7 | Agricultura | Ciano |

O foco principal da análise são **construção, estrada e floresta/vegetação**.

---

## Objetivo

Avaliar o impacto de três técnicas sobre a qualidade da segmentação:

1. **Transfer Learning** — encoder pré-treinado vs. encoder com pesos aleatórios.
2. **Data Augmentation** — flips, rotações, variação de brilho/contraste e recorte aleatório.
3. **Tiling (fatiamento 4×)** — cada imagem de treino é dividida em 4 quadrantes de 128×128, cada um redimensionado para 256×256, multiplicando o dataset de treino por 4 sem coletar novas imagens.

---

## Arquivos

| Arquivo | Descrição |
|---------|-----------|
| `LoveDA_Segmentacao_TransferLearning.ipynb` | Pipeline base (sem tiling) |
| `LoveDA_Segmentacao_TransferLearning-with-tilling.ipynb` | Pipeline com tiling 4× |

---

## Metodologia

### Configuração comum a ambos os notebooks

| Parâmetro | Valor |
|-----------|-------|
| Arquitetura | U-Net |
| Encoder | ResNet34 |
| Parâmetros totais | ~24,4 M |
| Tamanho de entrada | 256 × 256 |
| Épocas | 12 |
| Batch size | 8 |
| Otimizador | Adam (lr = 1e-3) |
| Função de perda | Cross-Entropy (ignora classe 0) |
| Divisão | 100 treino / 60 validação / 60 teste |
| Normalização | Média e desvio-padrão do ImageNet |

### Diferencial do notebook com tiling

O `LoveDADataset` recebe o parâmetro `tile=True`. Antes de qualquer transformação, cada imagem é cortada em 4 quadrantes (superior-esquerdo, superior-direito, inferior-esquerdo, inferior-direito). O resultado são **400 amostras de treino** em vez de 100 — a máscara é fatiada junto com a imagem, preservando os rótulos. Validação e teste continuam usando imagens inteiras (sem tiling).

### Data Augmentation (modelo M3)

- Flip horizontal e vertical (p=0,5)
- Rotação aleatória de 90° (p=0,5)
- Rotação livre ±20° (p=0,5)
- Variação de brilho/contraste ±20% (p=0,5)
- Random Resized Crop com escala 70–100% (p=0,3)

### Modelos treinados

| Modelo | Transfer Learning | Augmentation | Tiling |
|--------|:-----------------:|:------------:|:------:|
| M1 | Não | Não | Depende do notebook |
| M2 | Sim | Não | Depende do notebook |
| M3 | Sim | Sim | Depende do notebook |

### Métricas

- **mIoU** (mean Intersection over Union) — média do IoU de todas as classes exceto a classe 0.
- **Acurácia por pixel** — fração de pixels válidos classificados corretamente.
- **IoU por classe** — especialmente acompanhado para construção, estrada e floresta.

O IoU é calculado acumulando TP/FP/FN sobre todo o conjunto antes de dividir (forma padrão para segmentação semântica).

---

## Resultados

### Notebook base (sem tiling)

| Modelo | mIoU | Acurácia/pixel | IoU Construção | IoU Estrada | IoU Floresta |
|--------|:----:|:--------------:|:--------------:|:-----------:|:------------:|
| M1 (sem TL) | 0,1777 | 0,4354 | 0,3176 | 0,0000 | 0,0612 |
| M2 (TL) | **0,2770** | **0,5252** | **0,3961** | **0,2011** | **0,1654** |
| M3 (TL+Aug) | 0,2292 | 0,4888 | 0,3696 | 0,0002 | 0,1514 |

- Ganho do Transfer Learning (M2 − M1): **+0,099**
- Ganho do Augmentation (M3 − M2): −0,048

### Notebook com tiling 4×

| Modelo | mIoU | Acurácia/pixel | IoU Construção | IoU Estrada | IoU Floresta |
|--------|:----:|:--------------:|:--------------:|:-----------:|:------------:|
| M1 (sem TL) | 0,2337 | 0,4915 | 0,3489 | 0,1770 | 0,0519 |
| M2 (TL) | **0,3019** | **0,5302** | **0,4082** | 0,1127 | **0,2525** |
| M3 (TL+Aug) | 0,2577 | 0,5226 | 0,1853 | **0,2173** | 0,2137 |

- Ganho do Transfer Learning (M2 − M1): **+0,068**
- Ganho do Augmentation (M3 − M2): −0,044

### Comparativo entre notebooks (melhor modelo de cada)

| Configuração | Melhor modelo | mIoU |
|---|---|:---:|
| Sem tiling | M2 (TL) | 0,2770 |
| **Com tiling 4×** | **M2 (TL)** | **0,3019** |

O tiling aumentou o mIoU do melhor modelo em **+0,025** sem coletar novos dados, apenas explorando regiões locais das imagens de treino.

---

## Análise

- **Transfer Learning** foi consistentemente o fator de maior impacto: o encoder pré-treinado no ImageNet converge mais rápido e atinge IoU superior ao encoder treinado do zero, mesmo com apenas 100 imagens de treino.
- **Tiling** melhorou todos os modelos ao quadruplicar as amostras de treino, especialmente beneficiando M1 (sem TL), que mais sofre com dados escassos.
- **Data Augmentation** não produziu ganho líquido no mIoU nestas condições (12 épocas, base pequena), chegando a causar queda leve — provavelmente por introduzir ruído excessivo antes que o modelo estabilize. Seu benefício tende a aparecer com mais épocas.
- **Classes difíceis**: solo exposto e estrada foram as mais difíceis de segmentar (classes finas, raras, frequentemente confundidas com fundo ou construção). Fundo foi a classe mais fácil em ambos os notebooks.
- **Erros frequentes**: confusão solo exposto ↔ estrada, floresta ↔ agricultura, perda de vias estreitas, bordas imprecisas em construções pequenas.

---

## Como executar

```bash
# 1. Instalar dependências
pip install segmentation-models-pytorch albumentations tqdm

# 2. Abrir um dos notebooks (recomenda-se Google Colab com GPU)
# A base LoveDA (Val.zip) é baixada automaticamente do Zenodo na primeira execução.

# 3. Executar as células em ordem
# O treino dos 3 modelos leva ~10–20 min em GPU T4 e várias horas em CPU.
```

> **Dica de desempenho:** reduza `EPOCHS` ou `N_TRAIN` para experimentos rápidos. Para maior qualidade, aumente `EPOCHS`, use `IMG_SIZE=512` ou expanda o dataset com o split `Train` completo da LoveDA.

---

## Dependências principais

| Biblioteca | Versão testada |
|---|---|
| PyTorch | 2.12.1 |
| segmentation-models-pytorch | 0.5.0 |
| albumentations | 2.0.8 |
| Python | 3.12 |
