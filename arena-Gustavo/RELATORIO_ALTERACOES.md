# TankGrid - agente do Gustavo

Relatório de implementação e ensaio inicial | 09/12/2026

## Objetivo e base utilizada

Desenvolver uma política compartilhada para os três tanques, respeitando a
observação (41, 15, 15), as 81 ações e o upgrade automático. A base é o pacote
fornecido pelo professor. A pasta pública do Matheus, no commit registrado em
`docs/PROVENIENCIA.md`, ainda correspondia ao template original. Os ajustes e
pesos que ele treinou localmente não estavam disponíveis para comparação.

## Alteração de agent.py: arquitetura

O template fazia a média de cada canal e aplicava uma camada linear, perdendo
as posições dos objetos na janela. A nova rede separa a observação em:

1. 16 canais espaciais: três convoluções 2D, com 16, 32 e 32 canais de saída,
   kernels 3x3, strides 1, 2 e 2, padding 1 e ReLU. A grade 15x15 se torna
   15x15, 8x8 e 4x4; as 512 features finais são achatadas, preservando posição.
2. 25 escalares: extraídos de uma célula de cada canal constante e processados
   por uma camada de 32 unidades com ReLU.
3. Concatenação (512 + 32), camada compartilhada de 128 unidades com ReLU,
   saída de política com 81 logits e saída de valor com um escalar.

A rede tem **97.378 parâmetros**. A política produz probabilidades para as
combinações de movimento e tiro. A ação é amostrada com um gerador próprio,
semeado em reset(seed). A inferência padrão continua estocástica, como no
adaptador oficial para políticas on-policy. A cabeça de valor é usada no treino.
A observação é local e parcialmente observável; não afirmamos que ela contém
todo o estado do jogo nem que a CNN torna o ambiente totalmente observável.

## Alteração de train.py: algoritmo

O REINFORCE sem baseline foi substituído por **PPO com GAE e crítico aprendido**.
O script coleta ações, recompensas, valores e log-probabilidades sem construir
um grafo de gradientes durante a interação. Depois calcula vantagens e alvos
de valor, normaliza as vantagens e atualiza a rede em minibatches.

O PPO compara a probabilidade atual da ação com a probabilidade usada na coleta.
O objetivo com clipping reduz o incentivo a mudanças excessivas. O crítico
estima o retorno esperado; GAE combina erros temporais para estimar vantagens.
Entropia estimula exploração, clipping de gradiente limita gradientes e uma
checagem de KL interrompe atualizações quando a mudança estimada é excessiva.
Esses mecanismos não garantem convergência ou vitória.

Terminais zeram o bootstrap. Cortes de rollout mantêm o valor estimado do próximo
estado; truncamentos usam bootstrap sem propagar vantagens entre episódios.
Neste motor o fim de 800 passos é tratado como terminal. Cada transição do
PPO corresponde a UMA decisão de tanque; o desconto é aplicado por env.step,
não por passo do mundo. A sequência de observações alterna tanques vivos.

| Parâmetro | Template | Gustavo |
| --- | --- | --- |
| Algoritmo | REINFORCE sem baseline | PPO + GAE |
| Taxa de aprendizado | 0,0003 | 0,0003; fase heuristic de ensaio: 0,0001 |
| Gamma por decisão | 0,99 | 0,995 |
| Lambda GAE | Não usado | 0,95 |
| Coleta por atualização | Episódio inteiro | Até 512 decisões |
| Épocas / minibatch | Uma atualização | 4 épocas / 128 amostras |
| Clipping PPO | Não usado | 0,2 |
| Coeficiente de entropia | 0,001 | 0,01 |
| Coeficiente de valor | Não usado | 0,5 sobre metade do erro quadrático médio |
| Norma máxima do gradiente | 1,0 | 0,5 |
| Limite aproximado de KL | Não usado | 0,03 |

São parâmetros iniciais propostos, não hiperparâmetros ótimos demonstrados.
O gamma maior é uma tentativa de considerar consequências mais distantes
na sequência de decisões. A arquitetura foi mantida pequena para CPU.

## Registro, retomada e escolha dos pesos

Cada atualização gera `policy.pt` (última rede) e `resume.pt` (rede, otimizador,
contadores e estado do RNG). A retomada inicia uma nova partida, sem reproduzir
o meio de um episódio interrompido. Arquivos CSV registram treino e validação.
`best.pt` é selecionado por pontos médios de validação (3 por vitória, 1 por
empate), com desempate por saldo médio, em seeds separadas e nos dois lados.
É o melhor entre checkpoints avaliados nesse protocolo, não uma garantia global.

A recompensa padrão foi mantida: placar, captura/perda de torres, vitória/derrota
e aproximação das torres conforme o motor. Não adicionamos bônus de abate/XP nem
alteramos a função de recompensa do motor. Não afirmamos invariância da política
ótima do shaping sob todo gamma: utilizamos exatamente a recompensa fornecida.

## Avaliação realizada na preparação

O ensaio usou seed de treino 7, 12 partidas contra random e continuação por mais
100 partidas contra heuristic. A execução acumulou 132.530 decisões e 259
atualizações. O checkpoint selecionado da segunda fase foi o update 120, pela
validação nas seeds 20000 e 20001, com os lados alternados. Portanto, o arquivo
selecionado é anterior ao último checkpoint; não se devem atribuir a ele todas
as atualizações realizadas depois da sua seleção.

Após essa seleção, a rede foi congelada e avaliada nas seeds 40000 a 40009:

| Adversário | Partidas | Vitórias | Empates | Derrotas | Saldo médio |
| --- | --- | --- | --- | --- | --- |
| random | 20 | 14 | 2 | 4 | +204,40 |
| heuristic (default) | 20 | 0 | 0 | 20 | -407,35 |

Cada seed produziu dois jogos, alternando o lado do candidato. Usou-se o limite
oficial de 800 passos, admitindo vitória antecipada pelas torres. Não houve
atualização de pesos na avaliação. Os CSV/JSON e hashes estão em
`docs/resultados_preparacao/`.

**Conclusão do ensaio:** a versão testada venceu o aleatório em parte relevante
das partidas, mas não venceu o heuristic. É um ponto de partida funcional que
precisa de experimentação adicional, não um agente comprovadamente competitivo.
São avaliações de um treinamento, não múltiplos treinamentos independentes.
Não houve comparação com o agente treinado do Matheus por ausência dos pesos.

## Ferramentas e preservação do contrato

`tools/batalhar.py` separa os módulos dos dois agentes em processos, transmite
somente observações, troca os lados e exporta resultados e replays. Os agentes
não recebem game, RNG do motor ou objetos de tanques. Os bots oficiais usam
sua interface original. Essas ferramentas de desenvolvimento não entram no ZIP.

A pasta tankgrid, README do professor, RULES, requirements, versions, play.py e
submit.py foram preservados byte a byte. O agente importa somente NumPy e
PyTorch, carrega weights_path, não escreve arquivos, não usa rede/subprocessos
e retorna int de 0 a 80. O processo local de batalha não substitui o sandbox
oficial. Os 38 testes passaram; também foram verificados pesos realocados,
reprodutibilidade por seed, retomada e empacotamento com o submit.py original.

`equipe.json` contém a descrição destas alterações e espaços pendentes para
os dados reais da dupla. A submissão final deve conter os DOIS integrantes.
Se o Matheus for escolhido, a descrição deve ser adaptada ao código dele e
seus pesos devem ser empacotados com o agente correspondente.

## Roteiro breve para apresentar

"Mantivemos o ambiente e mudamos o agente e o treinamento. A CNN identifica
padrões espaciais na visão local; os escalares informam vida, placar e torres.
A política escolhe uma das 81 combinações de movimento e tiro. Treinamos com
PPO, usando um crítico e GAE para estimar vantagens. Avaliamos os checkpoints
sem atualizar seus pesos, em seeds separadas e com os lados alternados. No
ensaio inicial houve 14 vitórias em 20 jogos contra random e nenhuma contra
heuristic. A comparação com o agente do colega ainda depende dos pesos dele."

## Referências

- Pacote e regras do professor: https://github.com/albertiniufu/gbc063/tree/main/arena
- PPO: Schulman et al. (2017), https://arxiv.org/abs/1707.06347
- GAE: Schulman et al. (2015), https://arxiv.org/abs/1506.02438
