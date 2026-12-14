"""
U-Net com encoder ResNet pré-treinado, para o cenário de classificação.
"""

import segmentation_models_pytorch as smp

ENCODER = "resnet34"
PESOS_ENCODER = "imagenet"
# o encoder ja vem treinado: aplicar nele o mesmo passo do decoder, que comeca
# aleatorio, destruiria as features nas primeiras epocas. Fator classico de 1/10.
FATOR_LR_ENCODER = 0.1


def constroi_modelo(n_classes=3, encoder=ENCODER, pesos=PESOS_ENCODER):
    """U-Net com encoder pré-treinado.

    `pesos=None` desliga o pré-treino, o que serve para medir quanto dele veio
    da arquitetura e quanto veio do ImageNet.

    A normalização do ImageNet que o `train_resnet.py` já aplicava (MEDIA e
    DESVIO) é exatamente a que este encoder espera — trocar por estatística do
    próprio dataset desalinharia a entrada dos pesos pré-treinados.
    """
    return smp.Unet(encoder_name=encoder, encoder_weights=pesos,
                    in_channels=3, classes=n_classes)


def grupos_de_parametros(modelo, lr, fator=FATOR_LR_ENCODER):
    """Passo menor no encoder pré-treinado, passo cheio no decoder novo."""
    encoder = list(modelo.encoder.parameters())
    ids = {id(p) for p in encoder}
    resto = [p for p in modelo.parameters() if id(p) not in ids]
    return [{"params": encoder, "lr": lr * fator}, {"params": resto, "lr": lr}]
