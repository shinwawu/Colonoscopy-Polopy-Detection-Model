"""Prepara o conjunto de classificacao: mapa de rotulos por pixel, 0/1/2.

Entrada esperada (BKAI-IGH NeoPolyp, como vem do download):

    <bruto>/train/train/*.jpeg
    <bruto>/train_gt/train_gt/*.jpeg    mascara colorida, mesmo nome

o que temos que tratar:

**As 200 imagens de `test/` do zip nao tem mascara** - a nota saia pelo placar
do Kaggle, que fechou. So as 1000 de `train/` sao utilizaveis, e o split de
treino/validacao/teste e feito aqui.

**As mascaras vem em JPEG colorido**, nao em rotulo por pixel como a pagina da
BKAI descreve. Vermelho e neoplasico, verde e nao neoplasico, e a compressao
suja a borda: uma mascara de exemplo tem mais de mil cores BGR distintas. E
preciso limiarizar por canal e regravar em PNG para que 0/1/2 cheguem intactos
ao treino.

Nao existe negativo neste cenario: toda imagem tem polipo e a tarefa e dizer de
que tipo. Logo nao ha taxa de falso positivo em fundo para medir, e o criterio
de selecao de checkpoint passa a ser o Dice macro.
"""
import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

from ..comum import (FUNDO, NAO_NEOPLASICO, NEOPLASICO, agrupar_quase_duplicatas,
                     imagens_de, ler_imagem)

CLASSES = ["non-neoplastic", "neoplastic"]       # classes 0 e 1 do YOLO
SEMENTE = 42
# limiares de cor generosos de proposito: o que fica fora dos grupos e borda
# serrilhada da compressao, ~0,03% dos pixels, e vai para fundo
CANAL_ALTO, CANAL_BAIXO = 128, 100


def rotular(caminho, formato):
    """Mascara BGR do dataset -> mapa de rotulos 0 = fundo, 1 = nao neo, 2 = neo."""
    bgr = cv2.imread(str(caminho))
    if bgr is None:
        raise ValueError(f"Mascara ilegivel: {caminho}")
    if bgr.shape[:2] != formato:
        bgr = cv2.resize(bgr, (formato[1], formato[0]), interpolation=cv2.INTER_NEAREST)
    b, g, r = (bgr[:, :, i].astype(np.int16) for i in range(3))
    vermelho = (r > CANAL_ALTO) & (g < CANAL_BAIXO) & (b < CANAL_BAIXO)
    verde = (g > CANAL_ALTO) & (r < CANAL_BAIXO) & (b < CANAL_BAIXO)
    rot = np.full(formato, FUNDO, np.uint8)
    rot[verde] = NAO_NEOPLASICO
    rot[vermelho] = NEOPLASICO
    return rot


def limpar(rot):
    """Abertura e fechamento 3x3, uma classe por vez.

    Na mascara inteira, uma lesao neoplasica vizinha de uma nao neoplasica
    viraria um componente unico. O fechamento pode avancar 1 px sobre a outra
    classe; onde as duas reivindicam o mesmo pixel, vale a anotacao original.
    """
    k = np.ones((3, 3), np.uint8)
    limpa = np.full(rot.shape, FUNDO, np.uint8)
    for classe in (NAO_NEOPLASICO, NEOPLASICO):
        b = (rot == classe).astype(np.uint8)
        b = cv2.morphologyEx(b, cv2.MORPH_OPEN, k)
        b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, k)
        px = b.astype(bool)
        disputa = px & (limpa != FUNDO)
        if disputa.any():
            px &= ~disputa
            limpa[disputa & (rot == classe)] = classe
        limpa[px] = classe
    return limpa


def split_estratificado(arquivos, classes_de, rng, fracoes=(0.8, 0.1, 0.1), limiar=0.90):
    # faz split estratificado por grupo de quase-duplicatas, para que imagens muito parecidas fiquem no mesmo split. Retorna um dicionario com listas de arquivos para cada split. 
    # O split e feito por estrato de classes: cada grupo de quase-duplicatas e classificado pelo conjunto de classes presentes, e os grupos sao alocados para treino/validacao/teste de forma a manter a proporcao de cada estrato.
    grupos = agrupar_quase_duplicatas(arquivos, limiar)
    rng.shuffle(grupos)
    cotas = dict(zip(("train", "val", "test"), fracoes))
    saida = {k: [] for k in cotas}

    estratos = {}
    for grupo in grupos:
        chave = tuple(sorted(set().union(*(classes_de[p] for p in grupo))))
        estratos.setdefault(chave, []).append(grupo)
    for chave in sorted(estratos):
        bloco = estratos[chave]
        n = sum(len(g) for g in bloco)
        alocado = {k: 0 for k in cotas}
        for grupo in sorted(bloco, key=len, reverse=True):
            alvo = max(cotas, key=lambda k: cotas[k] * n - alocado[k])
            saida[alvo].extend(grupo)
            alocado[alvo] += len(grupo)
        print(f"  estrato {'+'.join(str(c) for c in chave):4s} {n:4d} imagens -> "
              + "  ".join(f"{k}={alocado[k]}" for k in cotas), flush=True)
    return saida


def preparar(bruto, saida, semente=SEMENTE):
    # prepara o conjunto de classificacao: mascara binaria 0/1/2, split estratificado e data.yaml para o YOLO
    # o split e feito por grupo de quase-duplicatas, para que imagens muito parecidas fiquem no mesmo split
    bruto, saida = Path(bruto).resolve(), Path(saida).resolve()
    if saida == bruto or bruto in saida.parents:
        raise ValueError("A saida deve ser separada da fonte")
    imagens = imagens_de(bruto / "train/train")
    gt = bruto / "train_gt/train_gt"
    if not imagens:
        raise ValueError(f"NeoPolyp ausente em {bruto}/train/train")
    if not gt.is_dir():
        raise ValueError(f"Mascaras ausentes em {gt}")

    mascaras = saida / "masks_multiclasse"
    mascaras.mkdir(parents=True, exist_ok=True)
    classes_de = {}
    for p in imagens:
        original = gt / p.name
        if not original.is_file():
            raise FileNotFoundError(f"Mascara ausente: {p.name}")
        rot = limpar(rotular(original, ler_imagem(p).shape[:2]))
        presentes = {int(c) for c in (NAO_NEOPLASICO, NEOPLASICO) if (rot == c).any()}
        if not presentes:
            raise ValueError(f"Mascara sem lesao apos o processamento: {p.name}")
        classes_de[p] = presentes
        if not cv2.imwrite(str(mascaras / f"{p.stem}.png"), rot):
            raise OSError(f"Falha ao salvar mascara: {p.name}")
    print(f"{len(imagens)} imagens rotuladas", flush=True)

    # o conversor do Ultralytics mapeia pixel i+1 -> classe i, entao os valores
    # 1 e 2 caem exatamente nas classes 0 e 1 declaradas no data.yaml
    from ultralytics.data.converter import convert_segment_masks_to_yolo_seg
    rotulos = saida / "labels_all"
    rotulos.mkdir(exist_ok=True)
    convert_segment_masks_to_yolo_seg(masks_dir=str(mascaras), output_dir=str(rotulos),
                                      classes=len(CLASSES))

    rng = random.Random(semente)
    print("Agrupando imagens:", flush=True)
    splits = split_estratificado(imagens, classes_de, rng)

    manifesto = {"classes": CLASSES, "semente": semente, "splits": {}}
    for split in ("train", "val", "test"):
        imdir, lbdir = saida / "images" / split, saida / "labels" / split
        imdir.mkdir(parents=True, exist_ok=True)
        lbdir.mkdir(parents=True, exist_ok=True)
        registros = []
        for p in splits[split]:
            poligono = rotulos / f"{p.stem}.txt"
            if not poligono.is_file() or not poligono.read_text().strip():
                raise ValueError(f"Poligono YOLO ausente: {p.name}")
            shutil.copy2(p, imdir / p.name)
            shutil.copy2(poligono, lbdir / f"{p.stem}.txt")
            registros.append({"imagem": p.name, "classes": sorted(classes_de[p])})
        manifesto["splits"][split] = registros
        n1 = sum(NAO_NEOPLASICO in r["classes"] for r in registros)
        n2 = sum(NEOPLASICO in r["classes"] for r in registros)
        print(f"{split}: {len(registros)} imagens  nao_neoplasico={n1}  neoplasico={n2}",
              flush=True)

    (saida / "split_manifest.json").write_text(json.dumps(manifesto, indent=2),
                                               encoding="utf-8")
    nomes = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    (saida / "data.yaml").write_text(
        f"path: {json.dumps(str(saida))}\ntrain: images/train\nval: images/val\n"
        f"test: images/test\nnames:\n{nomes}\n", encoding="utf-8")
    return manifesto


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bruto", type=Path, required=True,
                   help="Pasta do NeoPolyp, com train/ e train_gt/")
    p.add_argument("--saida", type=Path, required=True)
    p.add_argument("--semente", type=int, default=SEMENTE)
    a = p.parse_args()
    try:
        preparar(a.bruto, a.saida, a.semente)
    except (OSError, ValueError) as erro:
        p.exit(2, f"Erro: {erro}\n")
    print("Dados prontos em", a.saida.resolve())


if __name__ == "__main__":
    main()
