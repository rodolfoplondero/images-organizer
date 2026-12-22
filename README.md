# Images Organizer

Sugere uma ordem para as fotos usando reconhecimento facial. Feito para pastas com centenas de fotos de um evento (aniversário, festa) tiradas sem ordem, muitas vezes várias vezes na mesma pose.

As fotos **não são copiadas nem movidas**. Cada uma é só renomeada no lugar, com um número de sequência na frente:

```
IMG_1234.jpg  →  0001__IMG_1234.jpg
```

A ordem é uma corrente: cada foto é seguida da mais parecida com ela. As fotos repetidas de uma pose ficam coladas, e fotos parecidas vêm em seguida. "Parecida" junta três coisas:

- **Pessoas:** quem está na foto. Pesa mais que as outras duas. Rostos de fundo (menores que 1/3 do maior rosto) e pessoas que aparecem numa foto só não contam.
- **Pose:** onde está o rosto de cada pessoa no quadro, e o tamanho.
- **Imagem:** cores e formas gerais da foto.

Fotos quase iguais (a mesma pose tirada em sequência) ficam juntas mesmo quando um rosto não foi encontrado numa delas. Uma foto sem pessoa reconhecida (rosto virado, olhando para baixo) entra logo depois da foto quase igual a ela. As que não se parecem com nenhuma vêm no fim: primeiro as só com rostos desconhecidos, depois as sem rosto (bolo, decoração).

## Instalação (uma vez)

Requer Windows e [Python 3.12](https://www.python.org/downloads/) (o InsightFace ainda não tem pacote para 3.14).

1. Dê dois cliques em `setup.bat`.
2. Na primeira análise, o modelo de rostos (`buffalo_l`, ~300 MB) é baixado para `%USERPROFILE%\.insightface`.

## Uso

1. Abra `Organizar Fotos.bat`.
2. **Escolher pasta…** e **Analisar**. Leva ~0,3 a 1 s por foto na CPU. Pode parar e continuar depois: o que já foi analisado fica salvo.
3. Ao terminar, a janela mostra todas as fotos numeradas na ordem sugerida. Cada pessoa reconhecida tem um retângulo azul com P1, P2…
4. Ajuste o que quiser: clique para marcar (Ctrl ou Shift para várias) e arraste para outra posição. Para mover para longe, clique com o botão direito (ou Ctrl+M) e escolha **Mover para posição…** com o número desejado; também há **Mover para o início** e **Mover para o fim**. As fotos marcadas vão juntas, na ordem em que estavam. A ordem ajustada fica salva; **Refazer sugestão** descarta os ajustes.
5. O **Rigor** muda quando duas fotos contam como a mesma pessoa: diminua se a mesma pessoa for vista como duas, aumente se pessoas diferentes forem vistas como uma. Ele não mexe numa ordem que você ajustou nem numa ordem já aplicada; para recalcular, use **Refazer sugestão** (isso descarta as fotos que você arrastou).
6. No menu **Exibir > Por rosto**, a lista de pessoas aparece à esquerda; clique numa para ver só as fotos dela (o número continua sendo a posição na ordem). Ali também dá para usar o botão direito para mover uma foto para a posição N. **Exibir > Ordem sugerida** volta à lista completa, onde dá para arrastar. Atalhos: Ctrl+1 e Ctrl+2.
7. **Simular** mostra a lista de renomeações sem mexer em nada. **Aplicar** renomeia na ordem da tela e, com a opção **Gravar datas em sequência** marcada, dá a cada foto uma data 1 segundo depois da anterior, a partir da data e hora que você escolher (vem preenchida com a data mais antiga das fotos). Isso faz o Google Fotos, que ordena pela data e não pelo nome, mostrar a mesma ordem. Nas fotos JPEG a data é gravada dentro do arquivo (EXIF), sem mexer na imagem nem nos outros dados; nas outras muda só a data do arquivo.
8. **Desfazer última ação** volta um passo (renomeação ou mudança de ordem); depois de um **Aplicar** com datas, volta também as datas antigas. **Restaurar nomes originais** volta tudo ao nome de origem (e também pode ser desfeito).

Fotos novas adicionadas depois são analisadas no próximo **Analisar** e entram ao lado da foto mais parecida; **Aplicar** de novo renumera a pasta inteira. Pastas organizadas pela versão antiga (`pessoa_01__…`) passam para a sequência no próximo **Aplicar**; as correções antigas (juntar/tirar grupos) não valem mais.

## Google Fotos

O Google Fotos ordena pela data em que a foto foi tirada, não pelo nome. Por isso o **Aplicar** pode gravar datas em sequência (veja o passo 7). Se as fotos já foram enviadas antes, apague essas cópias no Google Fotos e esvazie a lixeira de lá antes de enviar de novo, para não ficar com as datas antigas. Num álbum, use **Ordenar fotos > Mais antigas primeiro**.

**Restaurar nomes originais** volta só os nomes; as datas antigas voltam com **Desfazer última ação**, um passo por vez.

## Formatos e escopo

JPG, PNG, HEIC/HEIF (iPhone), WEBP e BMP. Só a pasta escolhida, sem subpastas. Arquivos com conteúdo idêntico são analisados uma vez e o repetido é ignorado.

## Onde ficam os dados

Na pasta oculta `.images-organizer/` dentro da pasta das fotos:

- `state.json` nome original e atual de cada foto (identificada pelo hash do conteúdo) tamanho e data da foto, a ordem ajustada e o histórico para desfazer
- `faces.npz` vetores dos rostos (cache, evita analisar de novo)
- `looks.npz` resumo minúsculo de cada imagem, usado para comparar poses
- `thumbs/` miniaturas da janela

Apagar essa pasta não afeta as fotos, mas perde o histórico de desfazer e o cache.

## Desenvolvimento

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Os testes usam um detector falso e não precisam do modelo. A lógica fica em `organizer/core.py` e a janela em `organizer/gui.py`.

## Desenvolvimento

O GitHub Actions (`.github/workflows/ci.yml`) roda em cada pull request e em cada push para `main`:

- **Formato:** Prettier (Markdown, YAML, JSON), `ruff format` e `ruff check` (Python).
- **Segurança:** Bandit no código (falha a partir de severidade média) e pip-audit nas dependências.
- **Testes:** `pytest` no Ubuntu e no Windows, só com `requirements-test.txt` (os testes usam um detector de rostos falso).

Para rodar localmente: `ruff format . && ruff check . && python -m pytest -q`.
