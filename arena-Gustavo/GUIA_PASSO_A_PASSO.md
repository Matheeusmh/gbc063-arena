# TankGrid: guia do Gustavo no Windows / PowerShell

Execute um comando por vez no terminal do VSCode. Se aparecer erro, pare nesse
passo e leia a mensagem; não continue como se tivesse funcionado.

## 1. Entenda as duas pastas

Na raiz do repositório `gbc063-arena` haverá duas pastas irmãs:
`arena-matheus` e `arena-Gustavo`. Não coloque sua pasta dentro da dele.
Cada uma tem seu próprio `agent.py`, treino e pesos. A pasta de Gustavo inclui
uma cópia intacta do motor fornecido pelo professor.

A expressão "default" neste guia significa **heuristic**, o adversário padrão
do `train.py` do professor. Não significa uma rede treinada do template: essa
rede precisaria de seu próprio arquivo de pesos.

## 2. Baixar o repositório e abrir uma branch

Confirme que o Git está instalado:

```powershell
git --version
```

Se for a primeira cópia, no terminal da pasta onde guarda seus projetos:

```powershell
git clone https://github.com/Matheeusmh/gbc063-arena.git
cd gbc063-arena
git switch -c gustavo-ppo
```

Se já clonou antes, entre na cópia existente, veja `git status` e salve suas
alterações antes de atualizar. Com a cópia limpa e na branch principal:

```powershell
git pull --ff-only
git switch -c gustavo-ppo
```

Se a branch já existe, use `git switch gustavo-ppo`, sem `-c`.
Extraia o ZIP entregue no chat. Copie **a pasta arena-Gustavo inteira** para
esta raiz, ao lado de `arena-matheus`. Não substitua a pasta do Matheus.

```powershell
code .
cd arena-Gustavo
```

Se `code` não existir, abra o VSCode e use Arquivo > Abrir Pasta.

## 3. Criar um ambiente com as versões exatas

Este projeto exige Python **3.13.18**, torch **2.15.0**, NumPy **2.5.4**,
Gymnasium **1.4.0** e pygame **2.6.1**. Não reutilize a venv do MountainCar.

O comando `py` abaixo usa o Python que já existe apenas para instalar/executar
`uv`, que baixa a versão exata em um ambiente separado. `uv` não é dependência
do agente nem vai no ZIP do torneio.

```powershell
py -m pip install --upgrade uv
py -m uv python install 3.13.18
py -m uv venv --python 3.13.18 --seed .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tools\verificar.py --versions
```

Se o launcher `py` não existir, mas `python --version` funcionar, substitua
somente `py` por `python` nos três primeiros comandos. Não altere versões para
contornar falhas. O torch pode imprimir `2.15.0+cpu`; o validador aceita esse
sufixo mantendo a versão base. Estes comandos usam CPU. Não precisam de CUDA
nem de ativação de scripts PowerShell e não mudam sua ExecutionPolicy.

## 4. Preencher a equipe

```powershell
.\.venv\Scripts\python.exe tools\configurar_equipe.py
```

Digite nome do time, nomes completos e matrículas reais dos DOIS integrantes.
O nome de Gustavo já vem sugerido para confirmação. O texto `alteracoes` está
preenchido para esta implementação. Não invente matrículas. Enquanto houver
campos vazios, a submissão deve falhar, de propósito.

## 5. Teste rápido, antes de gastar tempo treinando

```powershell
.\.venv\Scripts\python.exe train.py --episodes 2 --max-steps 30 --rollout 64 --batch-size 32 --epochs 2 --eval-every 0 --out checkpoints\teste
.\.venv\Scripts\python.exe tools\verificar.py --versions --weights checkpoints\teste\policy.pt
```

Este teste usa partidas reduzidas. Seus resultados NÃO representam o torneio.
Não envie `checkpoints/teste/policy.pt`. Se repetir do zero, use outra pasta,
como `checkpoints/teste2`; o programa evita sobrescrever um treino existente.

Os testes completos de código são opcionais para o aluno (já foram executados
na preparação). `pytest` é ferramenta de teste, não dependência do agente:

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest tests -q
```

## Checkpoints de ensaio já incluídos (opcional)

O ZIP também inclui os pesos e logs usados na verificação, em
`checkpoints/ensaio_random` e `checkpoints/ensaio_heuristic`. Eles permitem
assistir imediatamente depois da instalação, antes do seu próprio treino:

```powershell
.\.venv\Scripts\python.exe play.py --weights checkpoints\ensaio_heuristic\best.pt --opponent heuristic --seed 41000
.\.venv\Scripts\python.exe play.py --replay replays\ensaio_gustavo_default.npz
```

Essa versão teve 14 vitórias, 2 empates e 4 derrotas contra random; perdeu
as 20 partidas contra heuristic nas seeds 40000-40009. Não é um campeão pronto.
Para aproveitar o treinamento e continuar a partir do último estado:

```powershell
.\.venv\Scripts\python.exe train.py --opponent heuristic --episodes 300 --max-minutes 120 --lr 0.0001 --seed 7 --resume checkpoints\ensaio_heuristic\resume.pt --out checkpoints\continuacao
```

Para partir especificamente da rede selecionada, use
`--resume checkpoints\ensaio_heuristic\best.pt` e uma pasta nova; isso inicia
novo otimizador. Se usar `continuacao`, troque os caminhos `fase2` nos comandos
seguintes por `continuacao`. Se quiser treinar do zero, siga a fase 1 abaixo.
Os checkpoints são ignorados pelo Git: vêm no ZIP do chat, mas não entram no
`git add arena-Gustavo`. Compartilhe só o modelo escolhido em `modelos/gustavo`.
As seeds 40000-40009 já foram usadas para o resultado deste ensaio; numa próxima
avaliação final use uma faixa nova, por exemplo 41000-41019.

## 6. Treinar a primeira fase contra random

```powershell
.\.venv\Scripts\python.exe train.py --opponent random --episodes 200 --max-minutes 60 --device cpu --seed 7 --out checkpoints\fase1
```

Treina até 200 partidas adicionais OU cerca de 60 minutos, o que vier primeiro.
A coleta respeita o orçamento, mas a atualização e a avaliação final podem
ultrapassá-lo. Não é estimativa de que 200 partidas serão suficientes.
Todas as partidas normais têm até 800 passos do mundo, como o torneio.
A validação padrão já mede contra heuristic em 2 seeds e nos dois lados (4 jogos).
É uma triagem pequena; a comparação final usará mais seeds.

Arquivos criados dentro de `checkpoints/fase1`:

| Arquivo | Uso |
| --- | --- |
| policy.pt | Última rede salva; serve para jogar. |
| resume.pt | Rede + otimizador + contadores/RNG; serve para continuar o treino. |
| best.pt | Melhor rede entre as avaliadas naquele protocolo de validação. |
| best.json | Critério, seed, placar e update da seleção. |
| episodes.csv | Retorno e placar das partidas de treino. |
| updates.csv | Perdas, entropia e KL por atualização. |
| validation.csv | Vitórias/empates/derrotas na validação. |
| runs.jsonl | Parâmetros de cada execução e retomada. |

O treinamento é sem janela. O programa não precisa mostrar a animação para
aprender. `best.pt` só aparece depois da primeira avaliação. Na dúvida sobre
qual arquivo existe, use:

```powershell
Get-ChildItem checkpoints\fase1
```

## 7. Parar e continuar

Um `Ctrl+C` pede salvamento. Espere o terminal voltar antes de fechar.
O script salva após cada atualização, mesmo sem interrupção.
Para continuar **a mesma fase**, sem recomeçar os pesos:

```powershell
.\.venv\Scripts\python.exe train.py --opponent random --episodes 200 --max-minutes 60 --seed 7 --resume checkpoints\fase1\resume.pt --out checkpoints\fase1
```

Os episódios são ADICIONAIS. Na retomada, uma nova partida começa; não é a
continuação exata de uma partida interrompida. Rede, otimizador e contadores
são recuperados. Mantenha a seed original na retomada de `resume.pt`.
Se mudar o protocolo de validação, use uma pasta nova.

## 8. Continuar contra heuristic (default)

```powershell
.\.venv\Scripts\python.exe train.py --opponent heuristic --episodes 300 --max-minutes 120 --lr 0.0001 --seed 7 --resume checkpoints\fase1\resume.pt --out checkpoints\fase2
```

A fase 2 parte do ÚLTIMO estado da fase 1, não necessariamente do best.pt.
Ela usa taxa de aprendizado menor e mantém os resultados da fase 1 guardados.
Não é garantido que a fase 2 fique melhor: compare os dois best.pt.
Para continuar depois:

```powershell
.\.venv\Scripts\python.exe train.py --opponent heuristic --episodes 300 --max-minutes 120 --lr 0.0001 --seed 7 --resume checkpoints\fase2\resume.pt --out checkpoints\fase2
```

Também é possível iniciar uma nova fase usando `--resume ...\best.pt`.
Nesse caso carrega somente a rede e inicia um novo otimizador/contadores.
Use uma pasta nova e registre que foi uma nova fase. Os pesos do Matheus
não podem ser carregados na CNN de Gustavo se a arquitetura for diferente.

## 9. Assistir seu agente

```powershell
.\.venv\Scripts\python.exe play.py --weights checkpoints\fase2\best.pt --opponent random --seed 30000
.\.venv\Scripts\python.exe play.py --weights checkpoints\fase2\best.pt --opponent heuristic --seed 30000 --save-replay replays\gustavo_default.npz
```

A janela mostra o Gustavo como azul. Espaço pausa; Esc fecha.
Ver um replay depois não exige os pesos:

```powershell
.\.venv\Scripts\python.exe play.py --replay replays\gustavo_default.npz --fps 8
```

## 10. Medir resultados sem janela

Cada seed gera DUAS partidas: Gustavo azul e Gustavo vermelho. Dez seeds
significam 20 partidas. A pontuação abaixo usa 3 por vitória, 1 por empate.
Os arquivos JSON e CSV são criados juntos. Não sobrescrevemos resultados:
se repetir, escolha outro `--out`.

```powershell
.\.venv\Scripts\python.exe tools\batalhar.py --weights-a checkpoints\fase2\best.pt --opponent random --seeds 10 --seed-start 30000 --out resultados\gustavo_random_v1.json
.\.venv\Scripts\python.exe tools\batalhar.py --weights-a checkpoints\fase2\best.pt --opponent heuristic --seeds 10 --seed-start 30000 --out resultados\gustavo_default_v1.json
```

Faça também para `checkpoints\fase1\best.pt`, com outros nomes de saída,
antes de assumir que a última fase é superior.

## 11. Obter o agente do Matheus

O GitHub público consultado não tinha pesos treinados nem alterações em
agent.py/train.py. Peça ao Matheus que compartilhe **o agent.py atualizado e
seus pesos correspondentes**, além de auxiliares usados na inferência.
O `.gitignore` original ignora `checkpoints/`, então dar `git push` no código
não publica automaticamente o modelo.

Uma organização simples para ELE compartilhar uma versão congelada, a partir
da raiz do repositório, é:

```powershell
New-Item -ItemType Directory -Force modelos\matheus
Copy-Item arena-matheus\agent.py modelos\matheus\agent.py
Copy-Item arena-matheus\checkpoints\policy.pt modelos\matheus\policy.pt
git add modelos\matheus
git commit -m "Compartilha agente treinado do Matheus"
git push
```

Ele deve trocar a origem de `policy.pt` se salvou com outro nome e copiar
os auxiliares de inferência, caso existam. Não use o código antigo com pesos
novos de outra arquitetura. Para você receber alterações já publicadas na
MESMA branch, use `git pull --ff-only` com sua cópia limpa. Se Matheus publicou
em outra branch, combinem a integração por Pull Request, sem sobrescrever
arquivos locais. Para um teste imediato ele também pode enviar a pasta por ZIP.

## 12. Gustavo contra Matheus

Se ele forneceu `modelos/matheus/agent.py` e `modelos/matheus/policy.pt`, execute
de dentro de `arena-Gustavo`:

```powershell
.\.venv\Scripts\python.exe tools\batalhar.py --weights-a checkpoints\fase2\best.pt --agent-b ..\modelos\matheus --weights-b ..\modelos\matheus\policy.pt --seeds 10 --seed-start 30000 --out resultados\gustavo_matheus_v1.json
```

Se os pesos ficaram na pasta original dele, esta é a alternativa:

```powershell
.\.venv\Scripts\python.exe tools\batalhar.py --weights-a checkpoints\fase2\best.pt --agent-b ..\arena-matheus --weights-b ..\arena-matheus\checkpoints\policy.pt --seeds 10 --seed-start 30000 --out resultados\gustavo_matheus_local_v1.json
```

Gustavo é sempre o candidato **A** nos resultados, mesmo quando joga de vermelho.
O script carrega cada código em seu próprio processo, evitando confundir os
arquivos `agent.py`. Cada agente recebe apenas `obs`. Não é o sandbox de
segurança oficial: use somente código conhecido da dupla. Exceções ou timeouts
interrompem a avaliação; não são ocultados como derrota normal.

Para GRAVAR e ASSISTIR o duelo, gere só duas partidas (uma seed):

```powershell
.\.venv\Scripts\python.exe tools\batalhar.py --weights-a checkpoints\fase2\best.pt --agent-b ..\modelos\matheus --weights-b ..\modelos\matheus\policy.pt --seeds 1 --seed-start 31000 --replays replays\duelo --out resultados\duelo_visual_v1.json
.\.venv\Scripts\python.exe play.py --replay replays\duelo\seed31000_aazul.npz --fps 8
.\.venv\Scripts\python.exe play.py --replay replays\duelo\seed31000_avermelho.npz --fps 8
```

## 13. Comparar também Matheus com o default

```powershell
.\.venv\Scripts\python.exe tools\batalhar.py --agent-a ..\modelos\matheus --weights-a ..\modelos\matheus\policy.pt --opponent heuristic --seeds 10 --seed-start 30000 --out resultados\matheus_default_v1.json
.\.venv\Scripts\python.exe tools\batalhar.py --agent-a ..\modelos\matheus --weights-a ..\modelos\matheus\policy.pt --opponent random --seeds 10 --seed-start 30000 --out resultados\matheus_random_v1.json
```

Escolham considerando vitórias/empates, pontos por partida e saldo médio contra
os mesmos adversários, além do duelo. Ganhar uma única partida não basta.
O retorno de treinamento não é a pontuação do torneio. Muitas seeds de avaliação
não são treinamentos independentes e não eliminam incerteza sobre outros times.

Depois de escolher, congelem código e pesos e confirmem em **novas seeds**:
repitam os comandos relevantes com `--seeds 20 --seed-start 40000` e arquivos
`..._final.json`. Se usarem esses resultados para ajustar de novo, eles passaram
a ser validação; separem outra faixa para uma avaliação final.

## 14. Subir seu código no GitHub

Você pode subir o código antes de terminar o treino. A partir de arena-Gustavo:

```powershell
cd ..
git status --short
git add arena-Gustavo
git diff --cached --stat
git commit -m "Adiciona agente CNN PPO do Gustavo e ferramentas de avaliacao"
git push -u origin gustavo-ppo
Start-Process "https://github.com/Matheeusmh/gbc063-arena/tree/gustavo-ppo/arena-Gustavo"
```

Esse push exige que Matheus tenha adicionado sua conta como colaborador e você
aceitado o convite. O login é feito no seu computador. Não envie senha/token no
chat. Sem permissão, use um fork e Pull Request ou peça o convite ao Matheus.
Abra Pull Request de `gustavo-ppo` para `main`; revisem e integrem antes da entrega.
Não use `git push --force` nem troque arquivos do Matheus pelos seus.

Para compartilhar seu checkpoint escolhido (a partir da raiz):

```powershell
New-Item -ItemType Directory -Force modelos\gustavo
Copy-Item arena-Gustavo\agent.py modelos\gustavo\agent.py
Copy-Item arena-Gustavo\checkpoints\fase2\best.pt modelos\gustavo\policy.pt
git add modelos\gustavo
git commit -m "Compartilha checkpoint avaliado do Gustavo"
git push
cd arena-Gustavo
```

Troque `fase2` por `fase1` se esse foi o escolhido. Não é necessário publicar
todos os checkpoints, a venv ou o resume.pt. Para publicar os resultados,
copie os JSON/CSV escolhidos para uma pasta rastreada, por exemplo `docs/resultados_finais`.

## 15. Gerar a submissão SE O GUSTAVO FOR ESCOLHIDO

Preencha a equipe e confira os dois integrantes. O `alteracoes` atual descreve
a versão do Gustavo; acrescente apenas o que foi realmente feito depois.
De dentro de `arena-Gustavo`:

```powershell
.\.venv\Scripts\python.exe tools\verificar.py --versions --weights checkpoints\fase2\best.pt
.\.venv\Scripts\python.exe submit.py --weights checkpoints\fase2\best.pt --dry-run
```

Se tudo passar e a dupla já decidiu o modelo, gere o arquivo oficial na RAIZ:

```powershell
.\.venv\Scripts\python.exe submit.py --weights checkpoints\fase2\best.pt --out ..\gbc063_submission.zip
.\.venv\Scripts\python.exe tools\verificar.py --zip ..\gbc063_submission.zip
```

O `submit.py` original pode avisar que os scripts em `tools/` não entram no ZIP.
Isso é esperado: são ferramentas locais, não auxiliares do agente. O ZIP deste
agente deve conter exatamente `agent.py`, `policy.pt` e `equipe.json`, planos.
Se já existe um ZIP oficial na raiz, façam uma cópia de segurança fora dela antes
de gerar outro: `submit.py` substitui o arquivo de saída.

Não use `--allow-version-mismatch` para enviar. Não desabilite verificações.
O arquivo deve ter o nome exato `gbc063_submission.zip`, e não o ZIP de desenvolvimento.

```powershell
cd ..
git add gbc063_submission.zip arena-Gustavo\equipe.json
git commit -m "Adiciona submissao validada do time"
git push
Start-Process "https://github.com/Matheeusmh/gbc063-arena"
```

Se ainda estão na branch de trabalho, integrem o Pull Request para `main`.
Confiram no navegador que o ZIP aparece na raiz da branch principal e que o
repositório é público. Enviem o link ao professor conforme a orientação dele.

## 16. Se o agente do Matheus for escolhido

Gerem o ZIP a partir da pasta DO MATHEUS, com o código e os pesos dele, e ajustem
`equipe.json` para descrever as alterações realmente presentes na versão enviada.
Não basta substituir os pesos dentro da pasta do Gustavo. Confirmem que o Matheus
modificou tanto a arquitetura/agente quanto o algoritmo, conforme o enunciado.
Os ajustes mais recentes dele não estavam publicados na versão consultada.

Com a equipe dele preenchida e o caminho dos pesos confirmado, a partir da raiz:

```powershell
cd arena-matheus
..\arena-Gustavo\.venv\Scripts\python.exe submit.py --weights checkpoints\policy.pt --dry-run
..\arena-Gustavo\.venv\Scripts\python.exe submit.py --weights checkpoints\policy.pt --out ..\gbc063_submission.zip
```

Esses comandos dependem de o código dele continuar compatível com a interface
oficial. A ferramenta `tools/verificar.py --zip` do Gustavo exige o agente Gustavo;
ela NÃO deve ser usada para verificar o conteúdo de uma submissão diferente.

## 17. Se quiser executar dentro do GitHub

Use um **Codespace**: página do repositório > Code > Codespaces > Create codespace.
Isso abre uma máquina com terminal; o site normal não executa Python. Codespaces
pode consumir cota/cobrança da sua conta; confira antes de criar. Não é necessário
para seguir este guia no seu notebook.

No terminal Linux do Codespace, depois de colocar a pasta na branch correta:

```bash
cd arena-Gustavo
python -m pip install uv
python -m uv python install 3.13.18
python -m uv venv --python 3.13.18 --seed .venv
.venv/bin/python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python tools/verificar.py --versions
.venv/bin/python tools/configurar_equipe.py
.venv/bin/python train.py --opponent random --episodes 200 --max-minutes 60 --out checkpoints/fase1
```

Nos demais comandos, troque `.\.venv\Scripts\python.exe` por `.venv/bin/python`
e as barras `\` por `/`. A avaliação sem janela e a geração de replays funcionam;
a janela pygame geralmente não aparece no navegador. Baixe os replays e veja-os
no Windows. Salve/publique os arquivos escolhidos antes de excluir um Codespace.

## 18. Limites e regras de desclassificação

O agente recebe somente a observação `(41,15,15)` e devolve inteiro de 0 a 80.
Lê os pesos do caminho recebido. Não importa o motor, não abre rede, não cria
subprocessos, não escreve arquivos e não usa o objeto do jogo. As ferramentas
locais fazem I/O e gerenciam processos, mas NÃO são enviadas como agente.
Motor, regras, versões, play.py e submit.py foram preservados por SHA-256.
O agente é pequeno, mas só o avaliador oficial pode decidir seus limites reais.
O README não publica orçamento numérico de tempo por ação. Os timeouts do script
de duelo são locais, não equivalentes aos do evento. Passar nos testes locais
não garante vitória nem substitui a validação oficial.
