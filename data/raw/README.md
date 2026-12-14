# Datasets

Os datasets **não acompanham o código** — baixe e extraia aqui. Nenhum deles é
redistribuível junto do repositório, e cada um tem a própria licença e exigência
de citação: confira na página da fonte antes de usar.

O layout abaixo é o que os scripts de `dados_*.py` esperam. Os caminhos são
passados por argumento, então outra organização funciona — só ajuste os comandos.

## Detecção

### Kvasir-SEG — obrigatório
1.000 imagens de pólipo com máscara, do Hospital Universitário de Bærum
(Noruega). <https://datasets.simula.no/kvasir-seg/>

```
data/raw/Kvasir-SEG/
  images/*.jpg
  masks/*.jpg          mesmo nome da imagem
```

### Negativos — opcional, mas é o que permite medir falso positivo
Frames de mucosa normal, **sem pólipo**. A classe `cecum` do HyperKvasir serve, e
vem da mesma fonte que o Kvasir-SEG, o que evita que o modelo separe positivo de
negativo pelo hospital em vez de pela lesão.
<https://datasets.simula.no/hyper-kvasir/>

```
data/raw/hyperkvasir/cecum/*.jpg
```

Sem negativos, `fp_fundos` vem vazio e o critério de seleção de checkpoint cai
para o Dice puro. O README principal explica por que isso importa.

## Classificação

### BKAI-IGH NeoPolyp — obrigatório
1.000 imagens com máscara colorida distinguindo neoplásico (vermelho) de não
neoplásico (verde), do Instituto de Gastroenterologia de Hanói (Vietnã).
<https://www.kaggle.com/competitions/bkai-igh-neopolyp/data>

```
data/raw/NeoPolyp/
  train/train/*.jpeg
  train_gt/train_gt/*.jpeg
```

As 200 imagens de `test/` do zip **não têm máscara** — a nota saía pelo placar do
Kaggle, que fechou. Só as 1.000 de `train/` são utilizáveis, e o split de
treino/validação/teste é feito por `src/classificacao/dados.py`.

## Pseudo-máscaras (opcional)

`src/classificacao/pseudo_mascaras.py` aproveita dataset que tem histologia mas
não tem máscara, só bounding box. Espera Pascal VOC: uma pasta de imagens e uma
de XML de mesmo nome, cada `<object>` com `<name>` (`adenomatous` ou
`hyperplastic`) e `<bndbox>`.

```
data/raw/<dataset>/
  Image/**/*.jpg
  Annotation/**/*.xml
```

**Confira a procedência dos frames antes de usar.** É comum um dataset embutir
imagens de outro — o campo `<path>` do XML às vezes revela isso. Se o dataset
embutido for o seu conjunto de teste independente, o resultado está contaminado.
