format:
	ruff format .

db:
	docker compose up -d db

run:
	python3 manage.py runserver localhost:8000

development:
	docker compose up --build

down:
	docker compose down

migrate:
	python3 manage.py migrate


makemigrations:
	python3 manage.py makemigrations

restart_db:
	docker compose down
	docker compose up -d db

restart_project:
	python3 manage.py migrate
	python3 manage.py runserver localhost:8000

restart:
	make restart_db && sleep 2 && make restart_project