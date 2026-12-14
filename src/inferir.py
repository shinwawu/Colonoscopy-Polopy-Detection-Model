"""Inferencia e validacao: roda um checkpoint num split e mede.

Os tres modelos entram pela mesma porta. Cada `carregar_*` devolve uma funcao
`predizer(imagem BGR) -> mascara` e a configuracao usada, e `validar` cuida do
resto. Assim os numeros de modelos diferentes sao produzidos pelo mesmo codigo
de medicao, se a medicao fosse duplicada por modelo, uma diferenca de resultado
poderia vir da medicao, nao do modelo.

    # deteccao
    python inferir.py --modelo unet  --pesos run/weights/best.pt --dados dados/ --split test
    python inferir.py --modelo yolo  --pesos run/weights/best.pt --dados dados/ --split test

    # classificacao
    python inferir.py --modelo resnet --pesos run/weights/best.pt --dados dados/ --split test
    python inferir.py --modelo yolo --classes 2 --pesos run/weights/best.pt --dados dados/

"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .comum import (carregar_casos, dice_iou, dispositivo, filtrar_area, ler_alvo,
                    ler_imagem, metricas_classificacao, normaliza,
                    resumir_classificacao, resumir_deteccao)

GRADE = 384


def carregar_unet(pesos, device="cpu", limiar=0.5):
    # carrega U-Net binaria, com decisao por limiar. Retorna funcao predizer e dicionario de configuracao.
    import torch
    from .deteccao.modelo import UNet

    pesos = Path(pesos)
    if not pesos.is_file():
        raise FileNotFoundError(f"Checkpoint nao encontrado: {pesos}")
    if not 0 <= limiar <= 1:
        raise ValueError("O limiar deve estar entre 0 e 1")
    device = dispositivo(device)
    ckpt = torch.load(pesos, map_location="cpu", weights_only=True)
    config, estado = ckpt["config"], ckpt["state_dict"]
    imgsz, base = int(config["imgsz"]), int(config["base"])
    modelo = UNet(n_channels=3, n_classes=1, base=base).to(device)
    modelo.load_state_dict(estado)
    modelo.eval()

    @torch.inference_mode()
    def predizer(img):
        x = normaliza(img, imgsz)[None].to(device)
        prob = torch.sigmoid(modelo(x))[0, 0].cpu().numpy()
        return (prob > limiar).astype(np.uint8)

    return predizer, {"modelo": "unet", "pesos": str(pesos.resolve()), "imgsz": imgsz,
                      "base": base, "limiar": limiar, "device": str(device)}


def carregar_resnet(pesos, device="cpu"):
    # carrega ResNet para classificacao, com decisao por argmax, sem limiar.
    import torch
    from .classificacao.modelo import ENCODER, constroi_modelo

    pesos = Path(pesos)
    if not pesos.is_file():
        raise FileNotFoundError(f"Checkpoint nao encontrado: {pesos}")
    device = dispositivo(device)
    ckpt = torch.load(pesos, map_location="cpu", weights_only=True)
    config, estado = ckpt["config"], ckpt["state_dict"]
    imgsz = int(config["imgsz"])
    # pesos=None: o state_dict ja traz tudo, baixar o ImageNet aqui so gastaria
    # rede para ser sobrescrito na linha seguinte
    modelo = constroi_modelo(int(config.get("n_classes", 3)),
                             config.get("encoder", ENCODER), None).to(device)
    modelo.load_state_dict(estado)
    modelo.eval()

    @torch.inference_mode()
    def predizer(img):
        x = normaliza(img, imgsz)[None].to(device)
        prob = torch.softmax(modelo(x), dim=1)[0]
        return prob.argmax(dim=0).cpu().numpy().astype(np.uint8)

    return predizer, {"modelo": "resnet-unet", "pesos": str(pesos.resolve()),
                      "imgsz": imgsz, "encoder": config.get("encoder", ENCODER),
                      "decisao": "argmax", "device": str(device)}


def carregar_yolo(pesos, device="cpu", imgsz=640, conf=0.25, classes=1):
    # carrega YOLO de segmentacao, com decisao por argmax, sem limiar.
    pesos = Path(pesos)
    if not pesos.is_file():
        raise FileNotFoundError(f"Checkpoint nao encontrado: {pesos}")
    if not 0 <= conf <= 1:
        raise ValueError("conf deve estar entre 0 e 1")
    device = str(dispositivo(device))
    from ultralytics import YOLO

    modelo = YOLO(str(pesos))
    if modelo.task != "segment":
        raise ValueError("Use um checkpoint YOLO de segmentacao")
    if len(modelo.names) != classes:
        raise ValueError(f"O checkpoint tem {len(modelo.names)} classes, "
                         f"e --classes diz {classes}")

    def predizer(img):
        r = modelo.predict(img, imgsz=imgsz, conf=conf, device=device,
                           retina_masks=True, verbose=False)[0]
        saida = np.zeros(img.shape[:2], np.uint8)
        if r.masks is None:
            return saida
        mapas = r.masks.data.cpu().numpy() > 0.5
        if classes == 1:
            # a uniao dos mapas preserva tambem os buracos das mascaras
            return mapas.any(axis=0).astype(np.uint8)
        # multiclasse: a classe do YOLO k vira o rotulo k+1 do nosso mapa, na
        # ordem de confianca crescente, para que a instancia mais confiavel
        # fique por cima onde duas se sobrepoem
        indices = r.boxes.cls.cpu().numpy().astype(int)
        confianca = r.boxes.conf.cpu().numpy()
        for i in np.argsort(confianca):
            saida[mapas[i]] = indices[i] + 1
        return saida

    return predizer, {"modelo": "yolo", "pesos": str(pesos.resolve()), "imgsz": imgsz,
                      "conf": conf, "classes": classes, "device": device}


def validar(casos, predizer, config, multiclasse=False, grade=GRADE, area_minima=None):
    # valida um conjunto de casos, medindo a qualidade da predicao. Retorna um dicionario com resumo e metricas por imagem.
    if area_minima is None:
        area_minima = 80 if multiclasse else 500
    classes_filtro = (1, 2) if multiclasse else (1,)
    linhas = []
    for caso in casos:
        img = ler_imagem(caso["imagem"])
        h, w = img.shape[:2]
        alvo = ler_alvo(caso, (h, w))
        pred = predizer(img)
        # a grade comum e o que torna U-Net e YOLO comparaveis
        pred = cv2.resize(pred.astype(np.uint8), (grade, grade),
                          interpolation=cv2.INTER_NEAREST)
        alvo = cv2.resize(alvo, (grade, grade), interpolation=cv2.INTER_NEAREST)
        pred = filtrar_area(pred, area_minima, classes_filtro)
        nome = Path(caso["imagem"]).name
        if multiclasse:
            linhas.append({"imagem": nome, **metricas_classificacao(pred, alvo)})
        else:
            d, i = dice_iou(pred > 0, alvo > 0)
            linhas.append({"imagem": nome, "presenca": caso["presenca"],
                           "detectou": int(pred.any()), "dice": d, "iou": i})
    resumo = (resumir_classificacao(linhas) if multiclasse else resumir_deteccao(linhas))
    return {"config": {**config, "grade": grade, "area_minima": area_minima},
            "resumo": resumo, "por_imagem": linhas}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelo", choices=["unet", "resnet", "yolo"], required=True)
    p.add_argument("--pesos", type=Path, required=True)
    p.add_argument("--dados", type=Path, required=True, help="Conjunto preparado")
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--saida", type=Path, help="Onde gravar resultado.json e o CSV")
    p.add_argument("--classes", type=int, default=1,
                   help="1 para deteccao, 2 para classificacao (so afeta o YOLO)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--limiar", type=float, default=0.5, help="So para a U-Net binaria")
    p.add_argument("--conf", type=float, default=0.25, help="So para o YOLO")
    p.add_argument("--imgsz", type=int, default=640, help="So para o YOLO")
    p.add_argument("--grade", type=int, default=GRADE)
    p.add_argument("--area-minima", type=int)
    a = p.parse_args()

    # a resnet e sempre multiclasse; o yolo depende de --classes; a unet, nunca
    multiclasse = a.modelo == "resnet" or (a.modelo == "yolo" and a.classes > 1)
    try:
        if a.modelo == "unet":
            predizer, config = carregar_unet(a.pesos, a.device, a.limiar)
        elif a.modelo == "resnet":
            predizer, config = carregar_resnet(a.pesos, a.device)
        else:
            predizer, config = carregar_yolo(a.pesos, a.device, a.imgsz, a.conf, a.classes)
        casos = carregar_casos(a.dados, a.split, multiclasse=multiclasse)
        resultado = validar(casos, predizer, {**config, "split": a.split},
                            multiclasse, a.grade, a.area_minima)
    except (OSError, ValueError) as erro:
        p.exit(2, f"Erro: {erro}\n")

    print(json.dumps(resultado["resumo"], indent=2, ensure_ascii=False))
    if a.saida:
        a.saida.mkdir(parents=True, exist_ok=True)
        (a.saida / "resultado.json").write_text(
            json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
        linhas = resultado["por_imagem"]
        campos = list(dict.fromkeys(k for l in linhas for k in l))
        with (a.saida / "por_imagem.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=campos)
            w.writeheader()
            w.writerows(linhas)
        print(f"Resultados em {a.saida.resolve()}")


if __name__ == "__main__":
    main()
