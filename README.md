# Detecção e Classificação de Pólipos em Colonoscopia

Comparação, em PyTorch, de duas famílias de modelos de **segmentação** para duas
perguntas clínicas sobre imagens de colonoscopia:

> **Detecção** — tem pólipo, e onde? · U-Net (do zero) vs YOLO11s-seg (COCO)
> **Classificação** — o pólipo é neoplásico ou não neoplásico? · ResNet34-U-Net (ImageNet) vs YOLO11s-seg (COCO)

Os três modelos são medidos pelo **mesmo código**, na **mesma grade** e no
**mesmo split de teste**, para que a diferença de resultado venha do modelo e não
da medição.

---

## Resumo do Projeto

1. **Segmentação nos dois cenários.** A resposta por imagem sai da máscara: não
   há cabeça de classificação separada. Isso vale para todos os modelos e é o que
   torna a comparação justa.
2. **Split por grupo de quase-duplicatas.** Nenhum dataset traz identificador de
   paciente. Frames quase idênticos do mesmo exame em splits diferentes fariam o
   teste medir memorização. `src/comum.py:agrupar_quase_duplicatas` agrupa por
   correlação em escala de cinza (limiar 0,90) e cada grupo vai inteiro para um
   split. Na classificação o split também é estratificado pelas classes presentes.
3. **Seleção de checkpoint que enxerga o falso positivo.** Na detecção o
   checkpoint é escolhido por `dice − peso_fp × fp_fundos`, medido em frames de
   mucosa normal. Pelo Dice puro, uma execução elegia uma época com 26 alarmes
   falsos em 101 frames de ceco, contra 5 numa época de Dice praticamente igual.
   Na classificação, que não tem negativos, o critério é o **Dice macro** das duas
   classes de lesão.
4. **Medição comum.** `src/inferir.py` mede os três modelos com a mesma função,
   projetando predição e alvo numa grade 384 × 384 antes de calcular Dice e IoU.
   A augmentation (flip nos dois eixos, rotação de até 15°) é idêntica em todos os
   treinos; o resto do catálogo do Ultralytics fica desligado.
5. **Pseudo-máscaras a partir de caixa.** `src/classificacao/pseudo_mascaras.py`
   usa a bounding box como prompt do SAM para aproveitar datasets com histologia,
   mas sem máscara (KUMC). Pseudo-máscara entra **só no treino**; validação e
   teste continuam com máscara humana.

---

## Arquiteturas

### U-Net (detecção, do zero) — `src/deteccao/modelo.py`

```
Input (3 x 384 x 384)
    ├── inc:   DoubleConv                       → 32  x 384 ─────────────── skip ──┐
    ├── down1: MaxPool2x2 → DoubleConv          → 64  x 192 ──────── skip ──┐      │
    ├── down2: MaxPool2x2 → DoubleConv          → 128 x 96  ─── skip ──┐    │      │
    ├── down3: MaxPool2x2 → DoubleConv          → 256 x 48  ─ skip ─┐  │    │      │
    └── down4: MaxPool2x2 → DoubleConv          → 512 x 24 (bottleneck)  │    │      │
    ├── up1:   ConvT2x2 → concat → DoubleConv   → 256 x 48  ◄───────┘  │    │      │
    ├── up2:   ConvT2x2 → concat → DoubleConv   → 128 x 96  ◄──────────┘    │      │
    ├── up3:   ConvT2x2 → concat → DoubleConv   → 64  x 192 ◄───────────────┘      │
    ├── up4:   ConvT2x2 → concat → DoubleConv   → 32  x 384 ◄──────────────────────┘
    └── outc:  Conv1x1 → logits (1 x 384 x 384) → sigmoide > 0,5
```

`DoubleConv` = (Conv3x3 → BatchNorm → ReLU) × 2. Largura base 32, ~7,8 M
parâmetros, inicialização Kaiming. O encoder ganha contexto (**o que** é pólipo);
o decoder recupera a resolução, e as skip connections devolvem o detalhe de borda
(**onde**, pixel a pixel).

### ResNet34-U-Net (classificação, ImageNet) — `src/classificacao/modelo.py`

```
Input (3 x 384 x 384)
    ├── Encoder ResNet34 (ImageNet): 5 estágios com blocos residuais → 512 x 12 x 12
    ├── Decoder U-Net: upsample → concat skip → (Conv3x3 → BN → ReLU) × 2, canais 256 → 16
    └── Conv → logits (3 x 384 x 384) → argmax
              classes: 0 fundo · 1 não neoplásico · 2 neoplásico
```

Construída com `segmentation_models_pytorch`. O encoder pré-treinado treina com
learning rate 10× menor que o decoder, para não apagar as features do ImageNet.
A perda combina cross-entropy com peso por classe e Dice multiclasse sem o fundo.

### YOLO11s-seg (os dois cenários, COCO) — `src/treinar_yolo.py`

```
Input (3 x 640 x 640)
    ├── Backbone: Conv stride 2 + C3k2 → SPPF → C2PSA (atenção)
    ├── Neck (PAN-FPN): funde as escalas P3 (1/8), P4 (1/16), P5 (1/32)
    └── Head Segment:
          ├── por instância: caixa + classe/confiança + 32 coeficientes de máscara
          └── Proto: 32 máscaras-base em 1/4 da resolução
        máscara = sigmoid(coeficientes · protos), recortada pela caixa → NMS
```

Raciocina por instância: primeiro acha cada pólipo, depois desenha a máscara.
Na inferência, a união das máscaras (detecção) ou a classe de maior confiança por
pixel (classificação) vira o mapa comparado com os outros modelos.

---

## Datasets

| Cenário                       | Treino                                                                | Validação / Teste                 | Classes                                |
| ------------------------------ | --------------------------------------------------------------------- | ----------------------------------- | -------------------------------------- |
| Detecção                     | Kvasir-SEG (800) + PolypDB (3.934) + ceco HyperKvasir (807 negativos) | Kvasir-SEG (100) + ceco (101), cada | 1 (`polyp`)                          |
| Classificação · BKAI        | BKAI-IGH NeoPolyp (799)                                               | BKAI (101 / 100)                    | 2 (`non-neoplastic`, `neoplastic`) |
| Classificação · BKAI + KUMC | BKAI (799) + KUMC com pseudo-máscaras do SAM (total 7.526)           | BKAI (101 / 100)                    | 2                                      |

- O **teste é sempre com máscara humana** e é o mesmo nos dois cenários de
  classificação; o KUMC só amplia o treino.
- No conjunto de detecção usado nos runs, o **PolypDB entra só no treino**;
  validação e teste são copiados do Kvasir-SEG. Nenhuma imagem de teste é idêntica
  (sha256) a uma de treino. `src/deteccao/dados.py` gera a versão base
  (Kvasir-SEG + ceco), sem o PolypDB.
- Cada conjunto preparado grava um `split_manifest.json`, e o `config.json` de cada
  run guarda o sha256 desse manifesto. É assim que se confere que um teste é o
  mesmo do treino.

---

## Estrutura do Projeto

```
├── pyproject.toml / uv.lock / requirements.txt   # dependências fixadas
├── src/
│   ├── comum.py                 # leitura, split por grupo, augmentation, métricas, filtro de área
│   ├── inferir.py               # inferência e validação — mede os três modelos
│   ├── treinar_yolo.py          # treino do YOLO11s-seg — serve os dois cenários
│   ├── deteccao/
│   │   ├── dados.py             # Kvasir-SEG + negativos → splits
│   │   ├── modelo.py            # U-Net treinada do zero
│   │   └── treinar.py           # treino da U-Net
│   └── classificacao/
│       ├── dados.py             # NeoPolyp → máscaras 0/1/2 + splits
│       ├── modelo.py            # U-Net com encoder ResNet34
│       ├── treinar.py           # treino da ResNet34-U-Net
│       └── pseudo_mascaras.py   # caixa → máscara via SAM
├── data/
│   ├── raw/                     # datasets baixados (veja data/raw/README.md)
│   ├── interim/                 # pseudo-máscaras geradas
│   └── processed/               # splits prontos para treino
├── runs/                        # um treino por pasta: config, histórico, curvas, pesos
│   ├── unet-det/  yolo-det/
│   ├── resnet-cls-bkai/  resnet-cls-kumc/
│   └── yolo-cls-bkai/  yolo-cls-kumc/
└── val/                         # saídas de validação: resultado.json, por_imagem.csv
```

---

## Instalação

Com [uv](https://docs.astral.sh/uv/), como os experimentos foram rodados:

```bash
uv sync --extra cuda130    # ou --extra cuda126, ou --extra cpu
```

Sem uv:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tudo roda como módulo, a partir da raiz do repositório (prefixe com `uv run` se
usar uv).

### Dados

Os datasets não acompanham o código. **`data/raw/README.md` diz quais são, onde
baixar e em que layout.** Para a classificação use o BKAI-IGH NeoPolyp original
(`train/train` e `train_gt/train_gt`); a pasta `test/` do zip não tem máscara.

```
data/raw/
├── Kvasir-SEG/{images,masks}/*.jpg
├── hyperkvasir/cecum/*.jpg
└── NeoPolyp/
    ├── train/train/*.jpeg
    └── train_gt/train_gt/*.jpeg
```

---

## Uso

### Preparar os dados

```bash
python -m src.deteccao.dados --bruto data/raw/Kvasir-SEG \
                             --negativos data/raw/hyperkvasir/cecum \
                             --saida data/processed/deteccao

python -m src.classificacao.dados --bruto data/raw/NeoPolyp \
                                  --saida data/processed/classificacao
```

### Pseudo-máscaras (opcional, KUMC)

```bash
python -m src.classificacao.pseudo_mascaras \
    --imagens data/raw/<dataset>/Image --anotacoes data/raw/<dataset>/Annotation \
    --saida data/interim/pseudo --device cuda:0
```

### Treinar

Os scripts de treino não têm linha de comando: os parâmetros (`DADOS`, `SAIDA`,
`DEVICE`…) são constantes no topo do arquivo, e a configuração usada fica gravada
no `config.json`. Se `SAIDA` já existir, o script aborta em vez de sobrescrever.

```bash
python -m src.deteccao.treinar          # U-Net
python -m src.classificacao.treinar     # ResNet34-U-Net
python -m src.treinar_yolo              # YOLO11s-seg; CENARIO = "deteccao" ou "classificacao"
```

### Avaliar

```bash
# detecção
python -m src.inferir --modelo unet --pesos runs/unet-det/weights/best.pt \
                      --dados data/processed/deteccao --split test --saida val/unet-det
python -m src.inferir --modelo yolo --pesos runs/yolo-det/weights/best.pt \
                      --dados data/processed/deteccao --split test --saida val/yolo-det

# classificação
python -m src.inferir --modelo resnet --pesos runs/resnet-cls-bkai/weights/best.pt \
                      --dados data/processed/classificacao --split test --saida val/resnet-cls-bkai
python -m src.inferir --modelo yolo --classes 2 --pesos runs/yolo-cls-bkai/weights/best.pt \
                      --dados data/processed/classificacao --split test --saida val/yolo-cls-bkai
```

Imprime o resumo e, com `--saida`, grava `resultado.json` e `por_imagem.csv`.

---

## Hiperparâmetros Principais

| Parâmetro                  | U-Net                       | ResNet34-U-Net                          | YOLO11s-seg                       |
| --------------------------- | --------------------------- | --------------------------------------- | --------------------------------- |
| Pesos iniciais              | aleatórios (Kaiming)       | encoder ImageNet                        | COCO                              |
| Entrada                     | 384 × 384                  | 384 × 384                              | 640 × 640                        |
| Épocas / paciência        | 100 / 25                    | 100 / 25                                | 100 / 25                          |
| Batch                       | 8                           | 8                                       | 8                                 |
| Otimizador                  | AdamW, lr 1e-3, cosine      | AdamW, lr 1e-3 (encoder 1e-4), cosine   | `auto` do Ultralytics, lr0 0,01 |
| Perda                       | 0,5 BCE + 0,5 Dice          | 0,5 CE ponderada + 0,5 Dice (sem fundo) | perdas do Ultralytics             |
| Decisão por pixel          | sigmoide > 0,5              | argmax                                  | conf ≥ 0,25 + NMS                |
| Seleção do checkpoint     | `dice − fp_fundos`       | Dice macro                              | fitness do Ultralytics (mAP)      |
| Área mínima de componente | 500 px                      | 80 px                                   | 500 / 80 px                       |
| Augmentation                | flip H/V + rotação ±15° | flip H/V + rotação ±15°             | flip H/V + rotação ±15°       |
| Precisão mista / semente   | AMP / 42                    | AMP / 42                                | AMP / 42                          |

---

## Resultados (teste)

Todos medidos por `src/inferir.py` na grade 384 × 384.

### Detecção — 100 imagens com pólipo (Kvasir-SEG) + 101 de ceco sem pólipo

| Modelo                | Dice            | IoU             | Sensibilidade | Falso positivo no ceco   |
| --------------------- | --------------- | --------------- | ------------- | ------------------------ |
| U-Net (do zero)       | 0,893           | 0,824           | 100%          | 8,9% (9 / 101)           |
| **YOLO11s-seg** | **0,925** | **0,878** | 100%          | **7,9% (8 / 101)** |

### Classificação — 100 imagens BKAI com máscara humana

| Modelo                | Treino      | Dice macro      | Dice neoplásico | Dice não neoplásico | Acurácia de classe |
| --------------------- | ----------- | --------------- | ---------------- | --------------------- | ------------------- |
| ResNet34-U-Net        | BKAI        | 0,673           | 0,789            | 0,557                 | 82,6%               |
| ResNet34-U-Net        | BKAI + KUMC | 0,650           | 0,870            | 0,431                 | 84,9%               |
| **YOLO11s-seg** | BKAI        | **0,721** | 0,815            | **0,627**       | 86,0%               |
| YOLO11s-seg           | BKAI + KUMC | 0,718           | **0,945**  | 0,491                 | 86,0%               |

O KUMC melhora a classe neoplásica e piora a não neoplásica nos dois modelos; o
Dice macro quase não muda. A classe não neoplásica, menor e menos frequente,
continua sendo o gargalo.

**Assimetria declarada:** na detecção, o YOLO parte do COCO e a U-Net do zero, e
parte da diferença vem daí. Na classificação, essa assimetria foi removida de
propósito com o encoder pré-treinado no ImageNet.

---

## Referências

- **Kvasir-SEG** — Jha et al., *Kvasir-SEG: A Segmented Polyp Dataset*, MMM 2020. [https://datasets.simula.no/kvasir-seg/](https://datasets.simula.no/kvasir-seg/)
- **HyperKvasir** — Borgli et al., *HyperKvasir, a comprehensive multi-class image and video dataset for gastrointestinal endoscopy*, Scientific Data 2020. [https://datasets.simula.no/hyper-kvasir/](https://datasets.simula.no/hyper-kvasir/)
- **BKAI-IGH NeoPolyp** — Lan et al., *NeoUNet: Towards accurate colon polyp segmentation and neoplasm detection*, 2021. [https://www.kaggle.com/competitions/bkai-igh-neopolyp](https://www.kaggle.com/competitions/bkai-igh-neopolyp)
- **PolypDB** — Jha et al., *PolypDB: A Curated Multi-Center Dataset for Development of AI Algorithms in Colonoscopy*, 2024.
- **KUMC** — Li et al., *Colonoscopy polyp detection and classification: Dataset creation and comparative evaluations*, PLOS ONE 2021.
- **U-Net** — Ronneberger, Fischer, Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
- **ResNet** — He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.
- **YOLO11** — Jocher, Qiu, *Ultralytics YOLO11*, 2024. [https://github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- **SAM** — Kirillov et al., *Segment Anything*, ICCV 2023.
