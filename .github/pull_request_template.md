## Descrição
<!-- Descreva de forma clara e objetiva o que este PR entrega e qual problema resolve. -->

## O que foi feito?
- [ ] Implementação da lógica no `Service` ou `Manager`.
- [ ] Criação/alteração de rotas (`urls.py`) e visualizações (`views.py`).
- [ ] Integração com o Postgres (criação/alteração de `Models` / `Migrations`).
- [ ] Implementação de `Serializers` para validação (Django Rest Framework).
- [ ] Atualização da documentação (`README.md`, Swagger/ReDoc).

## Como testar?

1. Execute as migrações (se aplicável):
    ```bash
    python manage.py migrate
    ```
2. Inicie o servidor:
    ```bash
    python manage.py runserver
    ```
3. Chame o(s) endpoint(s) afetados via Insomnia/Postman ou `curl`.
4. Rode a suíte de testes relacionada:
   ```bash
   python manage.py test <app>
   ```

## Checklist de verificação

- [ ] O código segue os padrões de estilo do projeto (PEP8).
- [ ] Foram adicionados/atualizados testes unitários ou de integração.
- [ ] A documentação (Swagger/OpenAPI) reflete as mudanças.
- [ ] As variáveis de ambiente foram atualizadas no `.env.example` (se aplicável).

## Links Relacionados

* Task: [Link para o Jira/Trello/Issue]
* Documentação: [Link para o Notion/Confluence]

## Screenshots / Logs (Opcional)


## Observações
<!-- Pontos de atenção, decisões de design, trade-offs, follow-ups. -->
