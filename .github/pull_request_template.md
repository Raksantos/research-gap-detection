## Description
<!-- Clearly and objectively describe what this PR delivers and which problem it solves. -->

## What was done?
- [ ] Logic implemented in a `Service`/`Manager`.
- [ ] Routes (`urls.py`) and views (`views.py`) created/changed.
- [ ] Postgres integration (`Models` / `Migrations` created/changed).
- [ ] `Serializers` implemented for validation (Django REST Framework).
- [ ] Documentation updated (`README.md`, Swagger/ReDoc).

## How to test?

1. Apply migrations (if applicable):
    ```bash
    python manage.py migrate
    ```
2. Start the server:
    ```bash
    make run
    ```
3. Call the affected endpoint(s) via Insomnia/Postman or `curl`.
4. Run the test suite:
    ```bash
    make test
    ```

## Verification checklist

- [ ] The code follows the project's style (`ruff format` / `ruff check`).
- [ ] Unit or integration tests were added/updated.
- [ ] The OpenAPI schema reflects the changes (`make schema`, then regenerate the frontend client).
- [ ] Environment variables were updated in `.env.example` (if applicable).

## Related links

* Task: [Link to Jira/Trello/Issue]
* Documentation: [Link to Notion/Confluence]

## Screenshots / Logs (optional)


## Notes
<!-- Points of attention, design decisions, trade-offs, follow-ups. -->
