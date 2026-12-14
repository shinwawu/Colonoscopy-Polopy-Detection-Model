"""
Treina a U-Net de encoder ResNet para classificacao e avalia no teste.
Diferencas em relacao a `deteccao/treinar.py`, e nenhuma e cosmetica:

Tres canais de saida, nao um. O alvo e um mapa de rotulos por pixel
(0 fundo, 1 nao neoplasico, 2 neoplasico) e a perda e cross-entropy, nao BCE. 
A decisao por pixel e o argmax; nao ha limiar a calibrar, porque deslocar um
limiar favoreceria uma classe sobre as outras duas sem um criterio que valha
para as tres ao mesmo tempo.

O criterio de selecao e o Dice macro, media das duas classes de lesao. Nao
existe negativo neste cenario, logo nao ha falso positivo em fundo para pesar. A
media sobre pixels deixaria a classe neoplasica, mais frequente e maior em area,
decidir sozinha o que e um bom modelo.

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
                     ler_alvo, ler_imagem, metricas_classificacao,
                     resumir_classificacao, semeia_worker)
from .modelo import ENCODER, constroi_modelo, grupos_de_parametros

N_CLASSES = 3            # fundo, nao neoplasico, neoplasico
SEMENTE = 42
EPOCAS, IMGSZ, BATCH = 100, 384, 8
LR, PACIENCIA, AREA_MINIMA = 1e-3, 25, 80

# ---- parametros desta execucao: nao ha linha de comando, edite aqui ----
# SAIDA tem de mudar a cada treino: o script aborta se a pasta ja existir, para
# nao sobrescrever um resultado que ja foi medido.
DADOS = Path("data/processed/classificacao")
SAIDA = Path("runs/resnet-classificacao")
# PRETREINO=False desliga o ImageNet, para medir quanto dele veio do pre-treino
PRETREINO = True
WORKERS = 4
DEVICE = "auto"      # "auto", "cpu", "cuda", "cuda:1", ...
AMP = True           # precisao mista; so tem efeito em CUDA


class Lesoes(Dataset):
    def __init__(self, dados, split, treino=False, imgsz=IMGSZ, semente=SEMENTE):
        self.casos = carregar_casos(dados, split, multiclasse=True)
        self.treino, self.imgsz, self.semente, self.epoca = treino, imgsz, semente, 0

    def define_epoca(self, epoca):
        self.epoca = epoca

    def __len__(self):
        return len(self.casos)

    def __getitem__(self, i):
        caso = self.casos[i]
        img = ler_imagem(caso["imagem"])
        msk = ler_alvo(caso, img.shape[:2])          # ja vem como 0/1/2
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
        msk = cv2.resize(msk, (self.imgsz, self.imgsz), interpolation=cv2.INTER_NEAREST)
        if self.treino:
            rng = random.Random(self.semente * 1_000_003 + self.epoca * 10_007 + i)
            img, msk = aumenta(img, msk, rng)
        img = (np.ascontiguousarray(img).astype(np.float32) / 255.0 - MEDIA) / DESVIO
        return (torch.from_numpy(img).permute(2, 0, 1),
                torch.from_numpy(np.ascontiguousarray(msk)).long())


ce = nn.CrossEntropyLoss()


def loss_dice_multiclasse(logit, alvo, eps=1.0):
    """Dice sobre as classes de lesao, ignorando o fundo.

    Incluir o fundo na conta faria a perda cair so por acertar o que e a maior
    parte da imagem.
    """
    p = torch.softmax(logit, dim=1)
    perdas = []
    for classe in (1, 2):
        pc = p[:, classe]
        ac = (alvo == classe).float()
        num = 2 * (pc * ac).sum(dim=(1, 2)) + eps
        den = pc.sum(dim=(1, 2)) + ac.sum(dim=(1, 2)) + eps
        perdas.append(1 - (num / den).mean())
    return sum(perdas) / len(perdas)


def perda(logit, alvo):
    return 0.5 * ce(logit, alvo) + 0.5 * loss_dice_multiclasse(logit, alvo)


@torch.no_grad()
def avalia(modelo, loader, area_minima=AREA_MINIMA, amp=True):
    device = next(modelo.parameters()).device
    modelo.eval()
    linhas, perdas = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            logit = modelo(x)
        logit = logit.float()
        perdas.append(perda(logit, y).item())
        pred = logit.argmax(dim=1).cpu().numpy().astype(np.uint8)
        alvo = y.cpu().numpy().astype(np.uint8)
        for p_i, a_i in zip(pred, alvo):
            p_i = filtrar_area(p_i, area_minima, classes=(1, 2))
            linhas.append(metricas_classificacao(p_i, a_i))
    resumo = resumir_classificacao(linhas)
    resumo["perda"] = float(np.mean(perdas))
    return resumo


def main():
    if SAIDA.exists():
        raise SystemExit(f"{SAIDA} ja existe; mude SAIDA para nao perder resultados")

    device = dispositivo(DEVICE)
    random.seed(SEMENTE)
    np.random.seed(SEMENTE)
    torch.manual_seed(SEMENTE)
    torch.cuda.manual_seed_all(SEMENTE)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    datasets = {s: Lesoes(DADOS, s, treino=s == "train", imgsz=IMGSZ,
                          semente=SEMENTE) for s in ("train", "val", "test")}
    gerador = torch.Generator().manual_seed(SEMENTE)
    loaders = {s: DataLoader(d, batch_size=BATCH, shuffle=s == "train",
                             num_workers=WORKERS, pin_memory=device.type == "cuda",
                             drop_last=s == "train" and len(d) >= BATCH,
                             generator=gerador if s == "train" else None,
                             worker_init_fn=semeia_worker)
               for s, d in datasets.items()}
    print("  ".join(f"{s}={len(d)}" for s, d in datasets.items()), flush=True)

    modelo = constroi_modelo(N_CLASSES, ENCODER,
                             "imagenet" if PRETREINO else None).to(device)
    opt = torch.optim.AdamW(grupos_de_parametros(modelo, LR), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCAS)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP and device.type == "cuda")

    pesos_dir = SAIDA / "weights"
    pesos_dir.mkdir(parents=True)
    config = {"modelo": "resnet-unet", "encoder": ENCODER, "n_classes": N_CLASSES,
              "pretreino": PRETREINO, "imgsz": IMGSZ, "batch": BATCH,
              "epocas_solicitadas": EPOCAS, "lr": LR, "semente": SEMENTE,
              "paciencia": PACIENCIA, "criterio_selecao": "dice_macro",
              "decisao": "argmax", "area_minima": AREA_MINIMA, "device": str(device),
              "media": MEDIA.tolist(), "desvio": DESVIO.tolist(),
              "dados": str(DADOS.resolve())}
    (SAIDA / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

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
        nota = m["dice_macro"]
        if nota is None:
            raise ValueError("Validacao sem lesao anotada; confira o split")
        historico.append({"epoca": ep, "perda_treino": soma / len(loaders["train"]), **m})
        print(f"ep {ep:3d}/{EPOCAS} treino={historico[-1]['perda_treino']:.4f} "
              f"dice_macro={nota:.4f} nao_neo={m['dice_nao_neoplasico']} "
              f"neo={m['dice_neoplasico']} acc_classe={m['acuracia_classe']}", flush=True)
        if nota > melhor:
            melhor, melhor_ep = nota, ep
            torch.save({"state_dict": modelo.state_dict(), "config": config, "epoca": ep},
                       pesos_dir / "best.pt")
        (SAIDA / "historico.json").write_text(json.dumps(historico, indent=2),
                                              encoding="utf-8")
        if ep - melhor_ep >= PACIENCIA:
            print(f"early stop: {PACIENCIA} epocas sem melhorar o Dice macro", flush=True)
            break

    best = pesos_dir / "best.pt"
    modelo.load_state_dict(torch.load(best, map_location=device,
                                      weights_only=True)["state_dict"])
    teste = avalia(modelo, loaders["test"], area_minima=AREA_MINIMA, amp=AMP)
    resultado = {"config": {**config, "epocas": len(historico), "melhor_epoca": melhor_ep},
                 "metricas_teste": teste, "val_melhor_dice_macro": melhor}
    (SAIDA / "resultado.json").write_text(json.dumps(resultado, indent=2), encoding="utf-8")
    print(json.dumps(teste, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
