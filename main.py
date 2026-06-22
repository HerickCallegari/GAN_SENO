"""
=============================================================================
GAN 
=============================================================================

Uma GAN (Generative Adversarial Network) é uma dupla de redes que aprendem
COMPETINDO entre si — como um falsificador e um detetive:

  - O GERADOR (falsificador) recebe ruído aleatório e tenta produzir pontos
    que pareçam dados reais.
  - O DISCRIMINADOR (detetive) recebe pontos e tenta dizer se são REAIS ou
    FALSOS (criados pelo gerador).

Os dois treinam em jogo de soma (quase) zero: cada vez que o detetive melhora,
o falsificador é forçado a melhorar também — e vice-versa. No equilíbrio, o
gerador produz amostras tão boas que o detetive não consegue mais distinguir.

Aqui, os "dados reais" são pontos sobre a curva y = sin(x).

"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


# =============================================================================
# 0. Preparação
# =============================================================================
# Antes do treino, fixamos hiperparâmetros reutilizados em todo o script.

torch.manual_seed(0)
np.random.seed(0)

DIM_RUIDO = 8       # tamanho do vetor de ruído que alimenta o gerador
LOTE      = 256     # quantos pontos por passo de treino (batch)
EPOCAS    = 4000    # nº total de rodadas do jogo adversário
INTERVALO = 50      # de quantas em quantas épocas a tela é atualizada


# -----------------------------------------------------------------------------
# 0.1 Dados reais
# -----------------------------------------------------------------------------
# Os dados "verdadeiros" são pontos (x, sin(x)) com x sorteado no intervalo
# [-3, 3]. É a distribuição que o gerador deve aprender a imitar.

def amostra_dados_reais(n):
    """Sorteia n pontos reais (x, sin(x)).

    Saída:
        tensor (n, 2) — cada linha é um par [x, y] com y = sin(x).
    """
    x = np.random.uniform(-3.0, 3.0, size=(n, 1))
    y = np.sin(x)
    return torch.from_numpy(np.hstack([x, y]).astype(np.float32))


# -----------------------------------------------------------------------------
# 0.2 As duas redes adversárias
# -----------------------------------------------------------------------------
# GERADOR: ruído (DIM_RUIDO) -> ponto 2D. É o "falsificador".
# DISCRIMINADOR: ponto 2D -> probabilidade de ser real (Sigmoid, 0 a 1).
#                É o "detetive".

gerador = nn.Sequential(
    nn.Linear(DIM_RUIDO, 32), nn.ReLU(),
    nn.Linear(32, 32),        nn.ReLU(),
    nn.Linear(32, 2),
)

discriminador = nn.Sequential(
    nn.Linear(2, 32),  nn.ReLU(),
    nn.Linear(32, 32), nn.ReLU(),
    nn.Linear(32, 1),  nn.Sigmoid(),   # saída em [0,1] = "chance de ser real"
)

# Perda: entropia cruzada binária. O detetive quer acertar real/falso;
# o gerador quer que o detetive erre (classifique seus falsos como reais).
criterio = nn.BCELoss()
otim_G = torch.optim.Adam(gerador.parameters(),       lr=0.001)
otim_D = torch.optim.Adam(discriminador.parameters(), lr=0.001)


# -----------------------------------------------------------------------------
# 0.3 Funções de visualização
# -----------------------------------------------------------------------------
# Uma grade fixa que cobre o plano: usada para pintar a zona de decisão do
# detetive (o fundo colorido) avaliando sua opinião em cada ponto da grade.

gx, gy = np.meshgrid(np.linspace(-3.5, 3.5, 120), np.linspace(-1.6, 1.6, 80))
grade = torch.from_numpy(
    np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float32)
)

plt.ion()
fig, ax = plt.subplots(figsize=(7.5, 4.2))
xx = np.linspace(-3, 3, 200)


def desenha(epoca, conf_falso, lote_real):
    """Redesenha a tela com o estado atual do treino.

    Argumentos:
        epoca      : número da época atual (para o título).
        conf_falso : confiança média do detetive em pontos falsos (0 a 1).
        lote_real  : array (LOTE, 2) com os reais vistos nesta época.
    """
    ax.clear()

    # Fundo: opinião do detetive em cada ponto da grade
    # (0 = falso/vermelho, 1 = real/verde).
    with torch.no_grad():
        op = discriminador(grade).numpy().reshape(gx.shape)
    ax.contourf(gx, gy, op, levels=20, cmap="RdYlGn", alpha=0.6, vmin=0, vmax=1)

    # Pontos atualmente gerados pelo gerador.
    with torch.no_grad():
        ger = gerador(torch.randn(800, DIM_RUIDO)).numpy()

    # Curva real de referência.
    ax.plot(xx, np.sin(xx), color="black", linewidth=1.5, alpha=0.5,
            label="curva real  y = sin(x)")
    # Lote real visto pelo detetive nesta época.
    ax.scatter(lote_real[:, 0], lote_real[:, 1], s=14, color="royalblue",
               edgecolor="white", linewidth=0.2,
               label="dados REAIS (vistos pelo detetive)")
    # Pontos do gerador.
    ax.scatter(ger[:, 0], ger[:, 1], s=10, alpha=0.5, color="darkorange",
               label="pontos do GERADOR")

    ax.set_xlim(-3.5, 3.5); ax.set_ylim(-1.6, 1.6)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title(f"Época {epoca:4d}  |  fundo verde = 'parece real' p/ o detetive  "
                 f"|  D acha falso 'real': {conf_falso*100:4.1f}%")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    plt.pause(0.001)


# =============================================================================
# 1. Treino adversário
# =============================================================================
# Cada época tem DOIS passos que se alternam:
#
#   PASSO D (detetive): mostramos reais e falsos. Ele aprende a dar nota
#       ALTA aos reais (alvo = 1) e nota BAIXA aos falsos (alvo = 0).
#       Os falsos vêm com .detach() para NÃO treinar o gerador neste passo.
#
#   PASSO G (falsificador): geramos falsos e tentamos enganar o detetive,
#       pedindo que ele os classifique como reais (alvo = 1). O gradiente
#       flui pelo detetive (congelado) até o gerador, ensinando-o a produzir
#       pontos que caiam na "zona verde".
#
# Esse vai-e-vem é o que faz a faixa verde abraçar a senoide.

def treina_discriminador():
    """Um passo de treino do detetive. Retorna o lote real usado (p/ plotar)."""
    reais  = amostra_dados_reais(LOTE)
    falsos = gerador(torch.randn(LOTE, DIM_RUIDO)).detach()   # não treina G aqui
    perda_D = (criterio(discriminador(reais),  torch.ones(LOTE, 1)) +
               criterio(discriminador(falsos), torch.zeros(LOTE, 1)))
    otim_D.zero_grad(); perda_D.backward(); otim_D.step()
    return reais


def treina_gerador():
    """Um passo de treino do falsificador (tentar enganar o detetive)."""
    falsos = gerador(torch.randn(LOTE, DIM_RUIDO))
    perda_G = criterio(discriminador(falsos), torch.ones(LOTE, 1))   # alvo: "real"
    otim_G.zero_grad(); perda_G.backward(); otim_G.step()


print("Iniciando treino adversário...\n")
print(f"  Épocas .........: {EPOCAS}")
print(f"  Tamanho do lote : {LOTE}")
print(f"  Dim. do ruído ..: {DIM_RUIDO}")
print(f"  Atualiza tela ..: a cada {INTERVALO} épocas\n")

for epoca in range(1, EPOCAS + 1):
    reais = treina_discriminador()   # passo do detetive
    treina_gerador()                 # passo do falsificador

    # Atualiza a telinha de tempos em tempos.
    if epoca == 1 or epoca % INTERVALO == 0:
        with torch.no_grad():
            conf = discriminador(gerador(torch.randn(1000, DIM_RUIDO))).mean().item()
        desenha(epoca, conf, reais.numpy())


# =============================================================================
# 2. Encerramento
# =============================================================================
print("\nTreino concluído. Feche a janela para encerrar.")

plt.ioff()
plt.show()