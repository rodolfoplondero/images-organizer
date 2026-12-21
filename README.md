# Images Organizer

Organiza fotos por pessoa usando reconhecimento facial. Feito para pastas com centenas de fotos de um evento (aniversário, festa) tiradas sem ordem.

As fotos **não são copiadas nem movidas**. Cada uma é só renomeada no lugar, com o nome do grupo na frente:

```
IMG_1234.jpg  →  pessoa_01__IMG_1234.jpg  →  Maria__IMG_1234.jpg
```

Ordenando a pasta por nome, as fotos de cada pessoa ficam juntas. Grupos especiais:

- `sem_rosto__` fotos sem nenhum rosto (bolo, decoração)
- `outros__` fotos em que só aparecem rostos que não se repetem em outras fotos

Numa foto com várias pessoas, ela fica no grupo do maior rosto que pertence a um grupo.

## Instalação (uma vez)

Requer Windows e [Python 3.12](https://www.python.org/downloads/) (o InsightFace ainda não tem pacote para 3.14).

1. Dê dois cliques em `setup.bat`.
2. Na primeira análise, o modelo de rostos (`buffalo_l`, ~300 MB) é baixado para `%USERPROFILE%\.insightface`.

## Uso

1. Abra `Organizar Fotos.bat`.
2. **Escolher pasta…** e **Analisar**. Leva ~0,3 a 1 s por foto na CPU. Pode parar e continuar depois: o que já foi analisado fica salvo.
3. Confira os grupos. Ajuste o **Rigor** se a mesma pessoa aparecer dividida (diminua) ou pessoas diferentes juntas (aumente). Reagrupar leva segundos.
4. **Simular** mostra a lista de renomeações sem mexer em nada. **Aplicar** renomeia.
5. Clique em **Ver fotos** para saber quem é cada grupo, escreva o nome no campo e clique em **Aplicar** de novo.
   - Mesmo nome em dois grupos junta os grupos.
   - Grupos com nome ficam travados quando você mexe no rigor; fotos novas parecidas entram neles.
6. Corrija o que o reconhecimento errou:
   - **Juntar:** marque 2 ou mais grupos da mesma pessoa (clique no rosto ou em *Selecionar*) e clique em **Juntar selecionados**.
   - **Tirar do grupo:** em **Ver fotos** (fotos inteiras, com um retângulo azul no rosto que decidiu o grupo), clique nas fotos erradas e em **Tirar do grupo**. A foto vai para o grupo de outro rosto dela, ou para `outros`.
   - **Mover para:** em **Ver fotos**, marque as fotos, escolha o grupo certo e clique em **Mover**. Funciona também para fotos de `outros`.
   - Essas correções ficam salvas e o slider de rigor nunca as desfaz. Depois clique em **Aplicar** para renomear os arquivos.
7. **Desfazer última ação** volta um passo (renomeação ou correção). **Restaurar nomes originais** volta tudo ao nome de origem (e também pode ser desfeito).

Fotos novas adicionadas à pasta depois são analisadas no próximo **Analisar**.

## Formatos e escopo

JPG, PNG, HEIC/HEIF (iPhone), WEBP e BMP. Só a pasta escolhida, sem subpastas. Arquivos com conteúdo idêntico são analisados uma vez e o repetido é ignorado.

## Onde ficam os dados

Na pasta oculta `.images-organizer/` dentro da pasta das fotos:

- `state.json` nome original e atual de cada foto (identificada pelo hash do conteúdo) e o histórico para desfazer
- `faces.npz` vetores dos rostos (cache, evita analisar de novo)
- `thumbs/` miniaturas da janela

Apagar essa pasta não afeta as fotos, mas perde o histórico de desfazer e o cache.

## Desenvolvimento

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Os testes usam um detector falso e não precisam do modelo. A lógica fica em `organizer/core.py` e a janela em `organizer/gui.py`.
