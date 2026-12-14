"""Transforma caixa em mascara usando o SAM, para aproveitar dataset so com caixa.

O problema: ha datasets grandes de colonoscopia com histologia confirmada
(adenomatous / hyperplastic) mas sem mascara - so bounding box. Treinar
segmentacao com eles exige inventar a mascara.

A ideia: usar o Segment Anything Model (SAM) para gerar pseudo-mascaras a partir
das caixas. O SAM e um modelo generico de segmentacao, que aceita prompt de
caixa e produz uma mascara. Ele foi treinado em 11M de imagens, e
generaliza bem para imagens de colonoscopia, mesmo que nunca tenha visto uma.
"""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from ..comum import FUNDO, NAO_NEOPLASICO, NEOPLASICO

PESOS = "sam2.1_b.pt"
MAX_COMPONENTES = 30
MAX_VAZAMENTO = 0.02
MIN_PREENCHIMENTO = 0.10
# histologia declarada no XML -> rotulo por pixel do nosso cenario
CLASSE_DE = {"adenomatous": NEOPLASICO, "hyperplastic": NAO_NEOPLASICO}


def caixas(xml):
    """[(classe, caixa)] de um XML Pascal VOC, ou None se o frame deve sair."""
    try:
        raiz = ET.parse(xml).getroot()
    except ET.ParseError:
        return None
    saida = []
    for o in raiz.findall("object"):
        nome = (o.findtext("name") or "").strip()
        if nome not in CLASSE_DE:
            return None                        # histologia desconhecida
        b = o.find("bndbox")
        try:
            v = [float(b.findtext(k).strip()) for k in ("xmin", "ymin", "xmax", "ymax")]
        except (AttributeError, ValueError):
            return None
        if v[2] <= v[0] or v[3] <= v[1]:
            return None                        # caixa degenerada
        saida.append((CLASSE_DE[nome], v))
    return saida


def indicadores(pred, caixa, formato):
    """So o que o filtro pode ver em producao: a mascara e a caixa do prompt."""
    h, w = formato
    x1, y1, x2, y2 = (max(0, min(lim - 1, int(round(v))))
                      for v, lim in zip(caixa, (w, h, w, h)))
    area_caixa = max(1, (x2 - x1 + 1) * (y2 - y1 + 1))
    dentro = int(pred[y1:y2 + 1, x1:x2 + 1].sum())
    area = int(pred.sum())
    n, _, _, _ = cv2.connectedComponentsWithStats(pred, 8)
    return {"preenchimento": dentro / area_caixa,
            "vazamento": 0.0 if area == 0 else 1.0 - dentro / area,
            "n_componentes": n - 1, "area": area}


def aceita(ind):
    return (ind["area"] > 0
            and ind["n_componentes"] <= MAX_COMPONENTES
            and ind["vazamento"] <= MAX_VAZAMENTO
            and ind["preenchimento"] > MIN_PREENCHIMENTO)


def gerar(imagens, anotacoes, saida, pesos=PESOS, device="cuda:0"):
    from ultralytics import SAM
    from ..comum import imagens_de

    imagens, anotacoes = Path(imagens).resolve(), Path(anotacoes).resolve()
    saida = Path(saida).resolve()
    arquivos = imagens_de(imagens)
    if not arquivos:
        raise ValueError(f"Nenhuma imagem em {imagens}")
    modelo = SAM(pesos)
    mascaras = saida / "masks"
    mascaras.mkdir(parents=True, exist_ok=True)

    contagem = {"aceito": 0, "sem_xml": 0, "fora": 0, "rejeitado": 0, "ilegivel": 0}
    registros = []
    for k, img_p in enumerate(arquivos):
        xml = anotacoes / f"{img_p.relative_to(imagens).with_suffix('')}.xml"
        if not xml.is_file():
            contagem["sem_xml"] += 1
            continue
        objetos = caixas(xml)
        if not objetos:
            contagem["fora"] += 1
            continue
        img = cv2.imread(str(img_p))
        if img is None:
            contagem["ilegivel"] += 1
            continue
        formato = img.shape[:2]
        rotulos = np.full(formato, FUNDO, np.uint8)
        inds, ok = [], True
        for classe, b in objetos:
            r = modelo(img, bboxes=[b], device=device, verbose=False)[0]
            if r.masks is None:
                ok = False
                break
            pred = (r.masks.data.cpu().numpy() > 0.5).any(0).astype(np.uint8)
            if pred.shape != formato:
                pred = cv2.resize(pred, (formato[1], formato[0]),
                                  interpolation=cv2.INTER_NEAREST)
            ind = indicadores(pred, b, formato)
            inds.append(ind)
            if not aceita(ind):
                ok = False                     # um reprovado derruba o frame todo
                break
            rotulos[pred.astype(bool)] = classe
        if not ok or not (rotulos != FUNDO).any():
            contagem["rejeitado"] += 1
            continue
        nome = str(img_p.relative_to(imagens).with_suffix("")).replace("/", "_")
        if not cv2.imwrite(str(mascaras / f"{nome}.png"), rotulos):
            raise OSError(f"Falha ao salvar {nome}")
        contagem["aceito"] += 1
        registros.append({"nome": nome, "imagem": str(img_p.relative_to(imagens)),
                          "classes": sorted({int(c) for c, _ in objetos}),
                          "indicadores": inds})
        if (k + 1) % 500 == 0:
            print(f"  {k + 1}/{len(arquivos)} vistos, {contagem['aceito']} aceitos",
                  flush=True)

    manifesto = {"pesos": pesos,
                 "filtro": {"max_componentes": MAX_COMPONENTES,
                            "max_vazamento": MAX_VAZAMENTO,
                            "min_preenchimento": MIN_PREENCHIMENTO},
                 "contagem": contagem, "registros": registros}
    (saida / "manifesto.json").write_text(json.dumps(manifesto, indent=1), encoding="utf-8")
    for k, v in contagem.items():
        print(f"  {k:12s} {v}")
    return manifesto


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--imagens", type=Path, required=True)
    p.add_argument("--anotacoes", type=Path, required=True, help="Pasta de XML Pascal VOC")
    p.add_argument("--saida", type=Path, required=True)
    p.add_argument("--pesos", default=PESOS)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    try:
        m = gerar(a.imagens, a.anotacoes, a.saida, a.pesos, a.device)
    except (OSError, ValueError) as erro:
        p.exit(2, f"Erro: {erro}\n")
    print(f"{m['contagem']['aceito']} pseudo-mascaras em {a.saida.resolve()}")


if __name__ == "__main__":
    main()
