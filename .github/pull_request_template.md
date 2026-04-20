## Descrição
Implementação da camada de ingestão (`ingestion`) do sistema de detecção de lacunas de pesquisa, incluindo conectores para OpenAlex e arXiv, normalização, filtragem, deduplicação, persistência opcional e endpoint REST de busca unificada.

## O que foi feito?
- [x] Implementação da lógica no `Service` ou `Manager` (`ingestion/services.py`, `ingestion/normalization.py`, `ingestion/dedup.py`, `ingestion/filters.py`).
- [x] Criação das rotas (`urls.py`) e visualizações (`views.py`) — endpoint `POST /api/ingest/search/`.
- [x] Integração com o Postgres (Criação de `Models` / `Migrations`) — `ingestion/models.py` e `ingestion/migrations/0001_initial.py`.
- [x] Implementação de Serializers para validação (Django Rest Framework) — `SearchRequestSerializer` e `SearchResponseSerializer`.
- [x] Conectores externos: `ingestion/connectors/openalex.py`, `ingestion/connectors/arxiv.py` e contrato base em `ingestion/connectors/base.py`.
- [x] Atualização do `README.md` com a especificação da camada de ingestão e da API.

## Como testar?

1. Execute as migrações:
    ```bash
    python manage.py migrate
    ```
2. Inicie o servidor:
    ```bash
    python manage.py runserver
    ```
3. Use o Insomnia/Postman para chamar o endpoint: `POST /api/ingest/search/`.
4. Payload esperado:
   ```json
   {
     "query": "retrieval augmented generation",
     "sources": ["openalex", "arxiv"],
     "limit": 20,
     "dedupe": true,
     "persist": false,
     "year_min": 2022,
     "year_max": 2026,
     "require_abstract": true
   }
   ```
5. Documentação interativa disponível em `/api/docs/` (Swagger) e `/api/redoc/`.
6. Rode a suíte de testes:
   ```bash
   python manage.py test ingestion
   ```

## Checklist de verificação

- [x] O código segue os padrões de estilo do projeto.
- [x] Foram adicionados/atualizados testes unitários ou de integração (`test_arxiv`, `test_openalex`, `test_dedup`, `test_normalization`, `test_view`).
- [x] A documentação (Swagger/OpenAPI) reflete as mudanças (via `drf-spectacular`).
- [ ] As variáveis de ambiente foram atualizadas no `.env.example`.

## Links Relacionados

* Task: [Link para o Jira/Trello/Issue]
* Documentação: [Link para o Notion/Confluence]

## Screenshots / Logs (Opcional)


## Observações

- [x] O código segue as normas da PEP8 (Estilo Python).
- [x] Foram adicionados/atualizados testes (pytest ou django.test).
- [x] A documentação (Swagger/ReDoc) reflete as mudanças.
- [ ] As variáveis de ambiente foram atualizadas no .env.example.
