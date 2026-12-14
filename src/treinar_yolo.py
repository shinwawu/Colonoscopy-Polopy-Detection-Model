"""Treina YOLO11-seg e avalia o melhor checkpoint no teste interno.

Serve os dois cenarios sem alteracao: quem define se e uma classe (polipo) ou
duas (nao neoplasico / neoplasico) e o `names:` do `data.yaml` que o
`dados_*.py` gerou.

"""
import json
from pathlib import Path

from .comum import dispositivo

MODELO = "yolo11s-seg.pt"
SEMENTE = 42
EPOCAS, IMGSZ, BATCH = 100, 640, 8
PACIENCIA = 25

# CENARIO escolhe o par data.yaml + pasta de saida. Os dois estao na mesma
# chave de proposito: trocar so um deles treinaria a deteccao gravando na pasta
# da classificacao, e o resultado ficaria rotulado errado.
CENARIO = "deteccao"     # "deteccao" ou "classificacao"
DADOS, SAIDA = {
    "deteccao": (Path("data/processed/deteccao/data.yaml"),
                 Path("runs/yolo-deteccao")),
    "classificacao": (Path("data/processed/classificacao/data.yaml"),
                      Path("runs/yolo-classificacao")),
}[CENARIO]
WORKERS = 4
DEVICE = "auto"      # "auto", "cpu", "cuda", "cuda:1", ...
AMP = True           # precisao mista; so tem efeito em CUDA


def main():
    if IMGSZ % 32:
        raise SystemExit("IMGSZ deve ser multiplo de 32")
    if not DADOS.is_file():
        raise SystemExit(f"data.yaml nao encontrado: {DADOS}. Prepare os dados antes.")
    # Absoluto antes de entregar ao Ultralytics: ele resolve `project` contra o
    # diretorio de settings dele, nao contra o diretorio atual, e um caminho
    # relativo acabaria em algo como ~/.../runs/segment/runs/<nome>.
    saida = SAIDA.resolve()
    if saida.exists():
        raise SystemExit(f"{saida} ja existe; mude SAIDA para nao perder resultados")
    device = str(dispositivo(DEVICE))

    from ultralytics import YOLO

    modelo = YOLO(MODELO)
    modelo.train(
        data=str(DADOS.resolve()), project=str(saida.parent), name=saida.name,
        epochs=EPOCAS, imgsz=IMGSZ, batch=BATCH, device=device, amp=AMP,
        patience=PACIENCIA, seed=SEMENTE, workers=WORKERS, cache=False,
        # a mesma augmentation da U-Net, e so ela
        flipud=0.5, fliplr=0.5, degrees=15,
    )
    # o caminho real que o treinador produziu, sem reconstruir um presumido
    pesos = Path(modelo.trainer.best).resolve()
    if not pesos.is_file():
        raise FileNotFoundError(f"O treino nao produziu o checkpoint esperado: {pesos}")

    melhor = YOLO(str(pesos))
    m = melhor.val(data=str(DADOS.resolve()), split="test", device=device,
                   imgsz=IMGSZ, batch=BATCH, workers=WORKERS,
                   project=str(saida.parent), name=f"{saida.name}_teste")
    resultado = {
        "config": {"modelo": MODELO, "epocas_solicitadas": EPOCAS, "imgsz": IMGSZ,
                   "batch": BATCH, "device": device, "amp": AMP,
                   "paciencia": PACIENCIA, "semente": SEMENTE,
                   "dados": str(DADOS.resolve()), "pesos": str(pesos)},
        # .map e o mAP50-95 (nao existe atributo map50_95); .map50 e o mAP em IoU 0.5
        "metricas_teste": {"box_map50": m.box.map50, "box_map50_95": m.box.map,
                           "seg_map50": m.seg.map50, "seg_map50_95": m.seg.map,
                           "precisao": m.box.mp, "recall": m.box.mr},
    }
    (saida / "resultado.json").write_text(json.dumps(resultado, indent=2), encoding="utf-8")
    print(json.dumps(resultado, indent=2))


if __name__ == "__main__":
    main()
