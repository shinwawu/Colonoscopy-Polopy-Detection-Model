"""Prepara o conjunto de deteccao: imagem, mascara binaria e rotulo YOLO.

Entrada esperada (Kvasir-SEG, como vem do download):

    <bruto>/images/*.jpg
    <bruto>/masks/*.jpg          mesmo nome da imagem


Mascara JPEG nao e binaria. O Kvasir-SEG entrega as mascaras em JPEG, e a
compressao suja a borda: uma mascara "preto e branco" chega com dezenas de
valores intermediarios. Limiar em 127, abertura para tirar ruido e fechamento
para fechar buraco, e regrava em PNG.

Realizamos a conversao das mascara binaria para poligonos YOLO, que sao os rotulos usados pelo detector.
O YOLO aceita apenas poligonos, e nao mascaras. O YOLO tambem exige que o poligono esteja dentro da imagem, e a conversao garante isso.

O split e por grupo, nao por imagem. O dataset nao traz identificador de
paciente nem de exame. Frames quase identicos do mesmo exame em splits
diferentes fazem o teste medir memorizacao. Ver `split_por_grupo` em comum.py.

Negativo e rotulo vazio. Um negativo entra com um .txt vazio e sem arquivo
de mascara. E o .txt vazio que distingue "confirmado sem lesao" de "anotacao
faltando".
"""
import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

from ..comum import imagens_de, ler_imagem, split_por_grupo

CLASSES = ["polyp"]
SEMENTE = 42


def binariza(caminho, formato):
    """Limiar 127, abertura e fechamento 3x3. Retorna mascara 0/1."""
    m = cv2.imread(str(caminho), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise ValueError(f"Mascara ilegivel: {caminho}")
    if m.shape != formato:
        m = cv2.resize(m, (formato[1], formato[0]), interpolation=cv2.INTER_NEAREST)
    b = (m > 127).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(b, cv2.MORPH_CLOSE, k)


def pares(bruto):
    """(imagem, mascara) casando pelo nome sem extensao."""
    bruto = Path(bruto)
    mascaras = {p.stem: p for p in imagens_de(bruto / "masks")}
    saida = []
    for img in imagens_de(bruto / "images"):
        if img.stem not in mascaras:
            raise FileNotFoundError(f"Mascara ausente para {img.name}")
        saida.append((img, mascaras[img.stem]))
    if not saida:
        raise ValueError(f"Nenhum par imagem/mascara em {bruto}")
    return saida


def preparar(bruto, saida, negativos=None, semente=SEMENTE):
    bruto, saida = Path(bruto).resolve(), Path(saida).resolve()
    if saida == bruto or bruto in saida.parents:
        raise ValueError("A saida deve ser separada da fonte")
    positivos = pares(bruto)
    print(f"{len(positivos)} positivos", flush=True)

    mascaras = saida / "masks_binary"
    mascaras.mkdir(parents=True, exist_ok=True)
    vazias = 0
    for img, msk in positivos:
        b = binariza(msk, ler_imagem(img).shape[:2])
        if not b.any():                       # mascara que sumiu no limiar
            vazias += 1
            continue
        if not cv2.imwrite(str(mascaras / f"{img.stem}.png"), b):
            raise OSError(f"Falha ao salvar mascara de {img.name}")
    if vazias:
        print(f"  {vazias} mascaras vazias apos o limiar, descartadas", flush=True)

    # poligonos do YOLO a partir das mascaras, todas de uma vez
    from ultralytics.data.converter import convert_segment_masks_to_yolo_seg
    rotulos = saida / "labels_all"
    rotulos.mkdir(exist_ok=True)
    convert_segment_masks_to_yolo_seg(masks_dir=str(mascaras), output_dir=str(rotulos),
                                      classes=len(CLASSES))

    rng = random.Random(semente)
    com_mascara = [img for img, _ in positivos if (mascaras / f"{img.stem}.png").is_file()]
    splits = split_por_grupo(com_mascara, rng)

    # os negativos entram no mesmo split dos positivos, tambem por grupo
    if negativos:
        arquivos_neg = imagens_de(negativos)
        if not arquivos_neg:
            raise ValueError(f"Nenhuma imagem negativa em {negativos}")
        print(f"{len(arquivos_neg)} negativos", flush=True)
        neg_splits = split_por_grupo(arquivos_neg, rng)
    else:
        neg_splits = {s: [] for s in splits}

    manifesto = {"classes": CLASSES, "semente": semente, "splits": {}}
    for split in ("train", "val", "test"):
        imdir, lbdir = saida / "images" / split, saida / "labels" / split
        imdir.mkdir(parents=True, exist_ok=True)
        lbdir.mkdir(parents=True, exist_ok=True)
        registros = []
        for img in splits[split]:
            poligono = rotulos / f"{img.stem}.txt"
            if not poligono.is_file() or not poligono.read_text().strip():
                raise ValueError(f"Poligono YOLO ausente: {img.stem}")
            shutil.copy2(img, imdir / img.name)
            shutil.copy2(poligono, lbdir / f"{img.stem}.txt")
            registros.append({"imagem": img.name, "negativo": False})
        for img in neg_splits[split]:
            shutil.copy2(img, imdir / img.name)
            # rotulo vazio: e isso que marca "confirmado sem lesao"
            (lbdir / f"{img.stem}.txt").write_text("", encoding="utf-8")
            registros.append({"imagem": img.name, "negativo": True})
        manifesto["splits"][split] = registros
        n = sum(r["negativo"] for r in registros)
        print(f"{split}: {len(registros) - n} positivos + {n} negativos", flush=True)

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
                   help="Pasta do Kvasir-SEG, com images/ e masks/")
    p.add_argument("--negativos", type=Path,
                   help="Pasta de frames de mucosa normal, sem polipo (opcional)")
    p.add_argument("--saida", type=Path, required=True)
    p.add_argument("--semente", type=int, default=SEMENTE)
    a = p.parse_args()
    try:
        preparar(a.bruto, a.saida, a.negativos, a.semente)
    except (OSError, ValueError) as erro:
        p.exit(2, f"Erro: {erro}\n")
    print("Dados prontos em", a.saida.resolve())


if __name__ == "__main__":
    main()
