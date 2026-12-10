# Arena Gustavo - comece aqui

Esta pasta deve ficar na raiz de `gbc063-arena`, ao lado de `arena-matheus`.
Leia `GUIA_PASSO_A_PASSO.md`. O texto do professor continua em `README.md`
e `RULES.md`, sem alterações.

**O GitHub guarda os arquivos. Os comandos Python são executados no terminal
local (PowerShell/VSCode) ou em um Codespace; não no campo de pesquisa do GitHub.**

## O que está pronto

- `agent.py`: CNN 2D + escalares, política com 81 ações e crítico; 97.378 parâmetros.
- `train.py`: PPO + GAE, checkpoints, retomada, logs CSV e validação.
- `tools/batalhar.py`: bots oficiais ou dois agentes, mesmas seeds e lados alternados.
- `tools/verificar.py`: fontes originais, versões, contrato básico e ZIP extraído.
- `tools/configurar_equipe.py`: preenche o JSON da dupla interativamente.
- `equipe.json`: texto das alterações pronto; nome do time, nome completo do
  segundo integrante e matrículas precisam ser confirmados/preenchidos.
- `RELATORIO_ALTERACOES.md` e PDF: explicação para apresentação.
- `docs/VERIFICACAO.md`: resultados efetivamente obtidos na verificação do pacote.
- `checkpoints/ensaio_random` e `checkpoints/ensaio_heuristic`: pesos e logs iniciais
  para assistir e continuar. Ainda não venceram o heuristic na avaliação realizada.

## O que ainda depende da dupla

1. Preencher os dados reais da equipe.
2. Treinar/continuar o próprio agente e avaliar os checkpoints.
3. Obter o `agent.py` atualizado e os pesos do Matheus (o par tem que corresponder).
4. Comparar os candidatos, escolher um e gerar o ZIP oficial na raiz do repositório.

Os dois ZIPs anexados eram idênticos (SHA-256 em `docs/PROVENIENCIA.md`).
A cópia pública do Matheus consultada também era igual ao template do professor;
não havia pesos ou hiperparâmetros novos. Portanto, os parâmetros deste pacote
são uma proposta documentada, não foram atribuídos ao Matheus.

O pacote de desenvolvimento entregue aqui NÃO é `gbc063_submission.zip`.
Nunca envie este pacote inteiro como a submissão oficial.
