# Verificação realizada em 09/12/2026

## Ambiente

Python 3.13.18, torch 2.15.0+cpu, numpy 2.5.4, gymnasium 1.4.0,
pygame 2.6.1. `submit.check_versions(strict=True)` aprovou o ambiente.
Pytest foi instalado apenas como ferramenta de desenvolvimento.

## Evidências técnicas

- 38 testes aprovados: regras e ambiente originais mais 13 casos do agente/PPO.
- GAE: terminal sem bootstrap, corte de rollout com bootstrap, truncamento sem
  vazamento entre episódios e propagação temporal conhecida.
- Atualização PPO alterou os parâmetros com valores finitos.
- `Agent.act` retornou inteiros no intervalo; reset com a mesma seed reproduziu
  a sequência de ações sobre a mesma observação.
- Modelo carregou em processo novo, em diretório temporário e com pesos renomeados.
- Treino curto e retomada de `resume.pt` executados com sucesso.
- Replay gravado foi ressimulado e reproduziu o resumo final.
- Módulos distintos de agente foram carregados em processos separados: teste
  técnico de duas partidas reduzidas contra uma rede original NÃO treinada.
  Isso não constitui avaliação do agente treinado do Matheus.
- Motor e arquivos oficiais preservados byte a byte conforme manifesto.
- `submit.py` original passou e produziu ZIP plano de 3 arquivos em diretório
  temporário, com dados fictícios explicitamente usados SOMENTE no teste.
  O ZIP de teste NÃO está neste pacote nem foi publicado.
- O ZIP de teste foi extraído e carregado em outro processo com sucesso.
- O `equipe.json` entregue continua pendente dos dados reais; o ZIP oficial
  definitivo só pode ser gerado depois de preencher esses dados e escolher o modelo.

## Ensaio de aprendizagem

- Primeiro estágio: 12 partidas contra random, seed base 7.
- Segundo estágio: 100 partidas adicionais contra heuristic, taxa 0,0001,
  retomando rede e otimizador do estágio anterior.
- Total executado: 112 partidas concluídas, 132.530 decisões, 259 atualizações.
- Checkpoint escolhido na segunda fase: update 120, pela validação (4 partidas,
  seeds 20000 e 20001, lados alternados). Não foi o último checkpoint.
- Avaliação posterior desse checkpoint: seeds 40000-40009, 20 partidas por
  adversário, pesos congelados, regras completas e lados alternados.

| Adversário | Vitórias | Empates | Derrotas | Saldo médio |
| --- | --- | --- | --- | --- |
| random | 14 | 2 | 4 | +204,40 |
| heuristic | 0 | 0 | 20 | -407,35 |

Arquivos brutos: `resultados_preparacao/`. Cada JSON registra hashes de código
 e pesos. A amostra de 4 partidas contra random incluída nessa pasta usa outro
checkpoint (o melhor da PRIMEIRA fase); não deve ser misturada com a tabela acima.

O ponto de partida funciona, mas não superou o heuristic. Não houve medição
contra o modelo treinado do Matheus: faltam seu código atualizado e seus pesos.
Uma sequência de 20 avaliações não equivale a 20 treinamentos independentes.

## Tempo e limites

A checagem inicial de inferência em CPU com checkpoint de teste mediu mediana
aproximada de 0,234 ms, p95 de 0,362 ms e máximo de 0,400 ms em 80 ações.
São valores desta máquina, não garantias para o notebook ou servidor do torneio.
A execução completa inclui motor, IPC e os dois times. Os JSON registram os
máximos observados nas partidas. O pacote oficial não especifica aqui um limite
numérico por ação. A validação final pertence ao professor.

Os tempos de treinamento da preparação não devem ser usados como previsão de
quanto levará no notebook do usuário.
