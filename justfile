set dotenv-load
set positional-arguments

# Показать список команд
default:
    @just --list

# Поставить зависимости, создать .env, включить git-хуки
setup:
    uv sync
    test -f .env || cp .env.example .env
    uv run prek install

# Исправить стиль и форматирование
format:
    uv run ruff check --fix .
    uv run ruff format .

# Все проверки, ничего не меняя
check:
    uv lock --check
    uv run ruff check .
    uv run ruff format --check .
    uv run mypy
    uv run pytest

# Тесты, например: just test tests/test_data.py
test *args:
    uv run pytest "$@"

# Сервер Prefect, http://127.0.0.1:4200
prefect:
    uv run prefect server start --host 127.0.0.1 --port 4200

# Средняя масса по видам, например: just summary --dataset файл.csv
summary *args:
    uv run python -m penguins.flows.summary "$@"

# Подготовить датасет, например: just prepare data/big.csv data/prepared-big --parts 100
prepare *args:
    uv run python -m penguins.ml.dataset "$@"
    
# Обучить сеть один раз, без серверов
train-local:
    uv run python -m penguins.ml.training