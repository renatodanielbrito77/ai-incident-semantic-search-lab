# Incident Semantic Search Lab

MVP local em Python para encontrar incidentes fictícios semanticamente parecidos usando embeddings do Ollama e busca vetorial no Qdrant.

## Escopo e limites

- CLI local; não há API web, agente, RAG, diagnóstico, severidade ou recomendação.
- Corpus totalmente fictício em [`data/incidents.jsonl`](data/incidents.jsonl).
- Embeddings gerados pelo Ollama com `nomic-embed-text-v2-moe`.
- Qdrant local via Docker Compose; o índice é reconstruível.
- Retorna os três vizinhos mais próximos por similaridade de cosseno.
- Consultas abaixo do limiar calibrado são rejeitadas sem afirmar que não existe causa relacionada.
- O score é uma similaridade, não uma probabilidade, e não prova mesma causa.

## Pré-requisitos

- Python 3.11+;
- Docker Desktop com Compose;
- Ollama instalado e em execução.

### Ambiente Python por projeto

O Python deve ser instalado uma vez por versão necessária, não uma vez por projeto. Cada projeto deve ter seu próprio ambiente virtual leve (`.venv`) e instalar as dependências declaradas no `pyproject.toml` dentro dele:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

Ao trocar de projeto, ative o `.venv` correspondente. Não instale dependências do projeto globalmente; isso evita conflitos entre projetos Python.

O cliente usa a API atual de embeddings do Ollama: `POST http://localhost:11434/api/embed`, com `model` e `input`. O modelo recomenda `search_document:` para documentos e `search_query:` para consultas. A referência consultada foi [Generate embeddings](https://docs.ollama.com/api/embed) e a página do [nomic-embed-text-v2-moe](https://ollama.com/library/nomic-embed-text-v2-moe).

## Instalação e execução

Execute os comandos a partir da raiz do projeto, onde estão `data/` e `docker-compose.yml`.

```bash
cd /caminho/para/ai-incident-semantic-search-lab
ollama pull nomic-embed-text-v2-moe
docker compose up -d qdrant

python -m incident_search.cli build-index
python -m incident_search.cli evaluate
python -m incident_search.cli search \
  "pagamentos ficaram lentos depois de aumentar conexões no pool do banco"
```

Se o Ollama já estiver aberto por outro processo e a API não enxergar o modelo baixado pelo CLI, use uma instância dedicada e informe a URL ao projeto:

```bash
OLLAMA_HOST=127.0.0.1:11435 ollama serve
OLLAMA_HOST=127.0.0.1:11435 ollama pull nomic-embed-text-v2-moe
OLLAMA_URL=http://127.0.0.1:11435 python -m incident_search.cli build-index
```

O comando `build-index` apaga e recria somente a coleção configurada (`incidents` por padrão). O manifesto fica em `artifacts/index_manifest.json` e contém modelo, dimensão, versão/hash do corpus e o limiar calibrado quando disponível.

Comandos úteis:

```bash
python -m incident_search.cli --help
python -m incident_search.cli search "texto do incidente" --limit 3
python -m incident_search.cli evaluate --json
python -m incident_search.cli build-index --dimension 256
```

O limiar é calculado em `evaluate`: para as consultas sem correspondência, usa o maior score do primeiro resultado e adiciona a margem configurada (`0.02`). O relatório também mostra Hit@3 nas dez consultas relevantes. Assim, o limiar é uma decisão observável dos dados desta avaliação, não um número apresentado como universal.

## Exemplo de saída

```text
Busca: pagamentos ficaram lentos depois de aumentar conexões no pool do banco
Limiar aplicado: 0.61

1. INC-007 | payments-api | Timeout intermitente em chamadas ao banco | score=0.78
2. INC-021 | billing-worker | Fila de cobranças acumulou após lentidão do banco | score=0.72
3. INC-012 | orders-api | Pool de conexões esgotado durante pico | score=0.68
```

Os scores acima são ilustrativos; os valores observados dependem do modelo baixado e da versão do Ollama. Execute `evaluate` para obter os valores deste ambiente.

## Arquitetura

```text
JSONL -> prefixo search_document: -> Ollama /api/embed -> Qdrant
consulta -> prefixo search_query: -> Ollama /api/embed -> Qdrant top-k
                                             |
                                  manifesto + limiar calibrado
```

O código usa a distância `COSINE` do Qdrant. A dimensão do índice é verificada contra a dimensão retornada pelo Ollama; mudar modelo ou dimensão exige reconstruir o índice.

## Validação

```bash
python -m pytest
python -m incident_search.cli validate-corpus
```

Os testes unitários não exigem Ollama nem Docker. A avaliação semanticamente real exige ambos, porque usa o modelo local escolhido.

## Conferência de conclusão do MVP

Todos os pontos do escopo aprovado foram entregues:

| Requisito | Situação |
| --- | --- |
| Interface de linha de comando | Entregue em `incident_search.cli` |
| Corpus fictício com cerca de 30 incidentes | 30 registros em `data/incidents.jsonl` |
| Embeddings locais via Ollama | `nomic-embed-text-v2-moe`, `POST /api/embed` |
| Índice local reconstruível | Qdrant com coleção recriada por `build-index` |
| Metadados do modelo e corpus | Manifesto com modelo, dimensão, versão e SHA-256 |
| Similaridade de cosseno e top 3 | Distância `COSINE`, limite padrão 3 |
| Resultado com ID, serviço, resumo e score | Entregue pela CLI |
| Rejeição por limiar | Limiar derivado da avaliação e persistido no manifesto |
| Avaliação | 10 consultas relevantes e 2 sem correspondência |
| Hit@3 | Calculado pelo comando `evaluate` |
| Instalação, exemplos e limitações | Documentados neste README |

Não há implementação pendente que seja necessária para este MVP. RAG, geração de respostas, agente, API web, diagnóstico, severidade e recomendação permanecem fora do escopo por decisão do projeto.

## Melhorias possíveis

Estas melhorias são posteriores ao MVP e não devem ser confundidas com requisitos faltantes:

### Prioridade alta — confiabilidade da avaliação

- Ampliar o conjunto de avaliação para dezenas ou centenas de consultas, com múltiplos julgamentos relevantes por consulta.
- Adicionar métricas como Precision@3, Recall@3, MRR, distribuição dos scores e matriz de falsos positivos/negativos.
- Criar um teste de integração opcional que suba Qdrant e valide indexação e consulta reais; manter os testes unitários sem dependências externas.
- Versionar também a versão do modelo e do runtime no manifesto para facilitar a reprodução dos resultados.

### Prioridade média — operação local

- Adicionar comando `healthcheck` para testar Ollama, modelo, Qdrant e compatibilidade da dimensão.
- Melhorar mensagens de erro para serviços indisponíveis, coleção ausente, modelo ausente e corpus inconsistente.
- Permitir arquivo de configuração ou opções CLI para URL, modelo, coleção, dimensão e margem do limiar.
- Medir e exibir latência de embedding e consulta, sem transformar o score em probabilidade.

### Prioridade baixa — evolução do experimento

- Comparar mais de um modelo de embedding mantendo o mesmo corpus e avaliação.
- Implementar atualização incremental do índice, em vez de somente reconstrução completa.
- Adicionar uma pequena visualização offline dos resultados da avaliação.
- Automatizar CI para testes unitários, validação do corpus e checagem do Compose; a avaliação real continuaria separada por depender de Ollama/Qdrant.

Nenhuma dessas melhorias autoriza inferir causa, repetir solução histórica ou tratar similaridade como probabilidade.

## Limitações

- Corpus pequeno, fictício e criado para demonstrar o fluxo; não mede qualidade de produção.
- Hit@3 não mede ranking completo, precisão, latência nem utilidade operacional.
- O limiar é calibrado com somente duas consultas sem correspondência e pode mudar com corpus, modelo ou idioma.
- Qdrant e Ollama não são iniciados pelo mesmo Compose: Ollama deve ser instalado/gerenciado no host para facilitar o uso do modelo local.
- Não há autenticação, observabilidade, controle de acesso ou persistência remota.
- Similaridade lexical/semântica pode aproximar relatos com sintomas parecidos, mesmo quando a causa é diferente. Nenhum resultado autoriza repetir uma solução histórica.
