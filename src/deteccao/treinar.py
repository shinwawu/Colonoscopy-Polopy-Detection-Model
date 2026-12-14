"""Treina a U-Net do zero para deteccao e avalia o melhor checkpoint no teste.

a metrica é criterio = dice - peso_fp * fp_fundos
"""
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from ..comum import (DESVIO, MEDIA, aumenta, carregar_casos, dispositivo, filtrar_area,
                     ler_alvo, ler_imagem, semeia_worker)
from .modelo import UNet

SEMENTE = 42
EPOCAS, IMGSZ, BATCH = 100, 384, 8
# BASE e a largura da primeira camada convolucional, que dobra a cada downsampling.
# AREA_MINIMA: um polipo real ocupa ~22k px em 384x384, entao mancha de poucas
# centenas de pixels na predicao e ruido, nao lesao.
LR, PACIENCIA, BASE, AREA_MINIMA = 1e-3, 25, 32, 500
# quanto 1 ponto de falso positivo custa, em pontos de Dice. 1.0 trata os dois
# em pe de igualdade.
PESO_FP = 1.0

# saida tem de mudar a cada treino: o script aborta se a pasta ja existir, para
# nao sobrescrever um resultado que ja foi medido.
DADOS = Path("data/processed/deteccao")
SAIDA = Path("runs/unet-deteccao")
WORKERS = 4
DEVICE = "auto"      # "auto", "cpu", "cuda", "cuda:1", ...
AMP = True           # precisao mista; so tem efeito em CUDA


# Dataset de polipos: cada item e (imagem, mascara) em tensores float32, normalizados
class Polipos(Dataset):
    def __init__(self, dados, split, treino=False, imgsz=IMGSZ, semente=SEMENTE):
        self.casos = carregar_casos(dados, split)
        self.treino, self.imgsz, self.semente, self.epoca = treino, imgsz, semente, 0

    def define_epoca(self, epoca):
        # a epoca entra na semente: o sorteio muda a cada volta sem deixar de
        # ser reprodutivel
        self.epoca = epoca

    def __len__(self):
        return len(self.casos)

    def __getitem__(self, i):
        caso = self.casos[i]
        img = ler_imagem(caso["imagem"])
        msk = (ler_alvo(caso, img.shape[:2]) > 0).astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
        msk = cv2.resize(msk, (self.imgsz, self.imgsz), interpolation=cv2.INTER_NEAREST)
        if self.treino:
            rng = random.Random(self.semente * 1_000_003 + self.epoca * 10_007 + i)
            img, msk = aumenta(img, msk, rng)
        img = (np.ascontiguousarray(img).astype(np.float32) / 255.0 - MEDIA) / DESVIO
        return (torch.from_numpy(img).permute(2, 0, 1),
                torch.from_numpy(np.ascontiguousarray(msk).astype(np.float32))[None])


# loss e metrica: BCE + Dice, com penalidade de falso positivo em fundo
bce = nn.BCEWithLogitsLoss()

# criterio de selecao do melhor checkpoint: dice - peso_fp * fp_fundos
def loss_dice(logit, alvo, eps=1.0):
    p = torch.sigmoid(logit)
    num = 2 * (p * alvo).sum(dim=(1, 2, 3)) + eps
    den = p.sum(dim=(1, 2, 3)) + alvo.sum(dim=(1, 2, 3)) + eps
    return 1 - (num / den).mean()

# criterio de selecao do melhor checkpoint: dice - peso_fp * fp_fundos
def perda(logit, alvo):
    """BCE + Dice: a BCE sozinha ignora o desbalanceamento lesao/fundo."""
    return 0.5 * bce(logit, alvo) + 0.5 * loss_dice(logit, alvo)


def criterio(m, peso_fp=PESO_FP):
    if m["fp_fundos"] is None:
        return m["dice"]
    return m["dice"] - peso_fp * m["fp_fundos"]


@torch.no_grad()
def avalia(modelo, loader, limiar=0.5, area_minima=AREA_MINIMA, amp=True):
    # avalia o modelo em um loader, medindo dice, iou, taxa de falso positivo em fundos e perda media. Retorna um dicionario com as metricas.
    device = next(modelo.parameters()).device
    modelo.eval()
    dices, ious, fp, n_fundo, perdas = [], [], 0, 0, []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            logit = modelo(x)
        perdas.append(perda(logit.float(), y).item())
        pred = (torch.sigmoid(logit.float()) > limiar).float()
        for p_i, y_i in zip(pred, y):
            m = filtrar_area(p_i[0].cpu().numpy().astype(np.uint8), area_minima)
            inter = float((m * y_i[0].cpu().numpy()).sum())
            soma = float(m.sum() + y_i.sum().item())
            uniao = float(((m + y_i[0].cpu().numpy()) > 0).sum())
            if y_i.sum() == 0:
                # imagem sem lesao anotada: aqui nao se mede Dice, mede-se alarme falso
                n_fundo += 1
                fp += int(m.sum() > 0)
            else:
                dices.append(2 * inter / soma if soma else 0.0)
                ious.append(inter / uniao if uniao else 0.0)
    return {"dice": float(np.mean(dices)) if dices else None,
            "iou": float(np.mean(ious)) if ious else None,
            "fp_fundos": fp / n_fundo if n_fundo else None,
            "perda": float(np.mean(perdas)), "n_positivos": len(dices), "n_fundos": n_fundo}


def main():
    # define parametros de treino, cria datasets e loaders, treina a U-Net e avalia o melhor checkpoint no teste.
    if IMGSZ % 16 or IMGSZ < 32:
        raise SystemExit("IMGSZ deve ser multiplo de 16 e >= 32")
    if SAIDA.exists():
        raise SystemExit(f"{SAIDA} ja existe; mude SAIDA para nao perder resultados")

    # seta o ambiente de reproducao: semente, device, cudnn deterministico
    device = dispositivo(DEVICE)
    random.seed(SEMENTE)
    np.random.seed(SEMENTE)
    torch.manual_seed(SEMENTE)
    torch.cuda.manual_seed_all(SEMENTE)
    # sem isso o backward das convolucoes escolhe algoritmos nao deterministicos
    # e dois treinos com a mesma semente divergem desde a primeira epoca
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # prepara o dataset e os loaders. O loader de treino sorteia a cada epoca, mas de forma reprodutivel.
    datasets = {s: Polipos(DADOS, s, treino=s == "train", imgsz=IMGSZ,
                           semente=SEMENTE) for s in ("train", "val", "test")}
    gerador = torch.Generator().manual_seed(SEMENTE)
    loaders = {s: DataLoader(d, batch_size=BATCH, shuffle=s == "train",
                             num_workers=WORKERS, pin_memory=device.type == "cuda",
                             drop_last=s == "train" and len(d) >= BATCH,
                             generator=gerador if s == "train" else None,
                             worker_init_fn=semeia_worker)
               for s, d in datasets.items()}
    print("  ".join(f"{s}={len(d)}" for s, d in datasets.items()), flush=True)

    # inicializa o modelo, otimizador, scheduler e scaler de precisao mista. Cria a pasta de pesos e grava a config.
    modelo = UNet(n_channels=3, n_classes=1, base=BASE).to(device)
    opt = torch.optim.AdamW(modelo.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCAS)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP and device.type == "cuda")

    # saida do treino: pasta de pesos, config.json, historico.json e resultado.json
    pesos_dir = SAIDA / "weights"
    pesos_dir.mkdir(parents=True)
    config = {"modelo": "unet", "base": BASE, "imgsz": IMGSZ, "batch": BATCH,
              "epocas_solicitadas": EPOCAS, "lr": LR, "semente": SEMENTE,
              "paciencia": PACIENCIA, "peso_fp": PESO_FP,
              "criterio_selecao": "dice - peso_fp * fp_fundos", "limiar": 0.5,
              "area_minima": AREA_MINIMA, "device": str(device),
              "media": MEDIA.tolist(), "desvio": DESVIO.tolist(),
              "dados": str(DADOS.resolve())}
    (SAIDA / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # comeca o treino, medindo a perda media no treino e dice, iou e taxa de falso positivo no val. O melhor checkpoint e gravado em best.pt.
    # early stop: se PACIENCIA epocas passarem sem melhorar o criterio, para
    # o treino. O criterio e dice - peso_fp * fp_fundos, e o checkpoint com maior criterio e o que sera avaliado no teste.
    melhor, melhor_ep, historico = -1.0, 0, []
    for ep in range(1, EPOCAS + 1):
        datasets["train"].define_epoca(ep)
        modelo.train()
        soma = 0.0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=scaler.is_enabled()):
                logit = modelo(x)
                valor = perda(logit.float(), y)
            scaler.scale(valor).backward()
            scaler.step(opt)
            scaler.update()
            soma += valor.item()
        sched.step()
        m = avalia(modelo, loaders["val"], area_minima=AREA_MINIMA, amp=AMP)
        if m["dice"] is None:
            raise ValueError("Validacao sem mascara positiva; confira o split")
        nota = criterio(m, PESO_FP)
        historico.append({"epoca": ep, "perda_treino": soma / len(loaders["train"]),
                          **m, "criterio": nota})
        print(f"ep {ep:3d}/{EPOCAS} treino={historico[-1]['perda_treino']:.4f} "
              f"val_dice={m['dice']:.4f} iou={m['iou']:.4f} fp={m['fp_fundos']} "
              f"criterio={nota:.4f}", flush=True)
        if nota > melhor:
            melhor, melhor_ep = nota, ep
            # a config viaja junto dos pesos: a inferencia nao depende dos
            # defaults deste arquivo
            torch.save({"state_dict": modelo.state_dict(), "config": config, "epoca": ep},
                       pesos_dir / "best.pt")
        (SAIDA / "historico.json").write_text(json.dumps(historico, indent=2),
                                              encoding="utf-8")
        if ep - melhor_ep >= PACIENCIA:
            print(f"early stop: {PACIENCIA} epocas sem melhorar o criterio", flush=True)
            break

    # o melhor checkpoint e carregado e avaliado no teste, medindo dice, iou, taxa de falso positivo em fundos e perda media.

    best = pesos_dir / "best.pt"
    modelo.load_state_dict(torch.load(best, map_location=device,
                                      weights_only=True)["state_dict"])
    teste = avalia(modelo, loaders["test"], area_minima=AREA_MINIMA, amp=AMP)
    resultado = {"config": {**config, "epocas": len(historico), "melhor_epoca": melhor_ep},
                 "metricas_teste": teste, "val_melhor_criterio": melhor,
                 "val_dice_na_melhor_epoca": historico[melhor_ep - 1]["dice"],
                 "val_fp_fundos_na_melhor_epoca": historico[melhor_ep - 1]["fp_fundos"]}
    (SAIDA / "resultado.json").write_text(json.dumps(resultado, indent=2), encoding="utf-8")
    print(json.dumps(resultado["metricas_teste"], indent=2), flush=True)


if __name__ == "__main__":
    main()
