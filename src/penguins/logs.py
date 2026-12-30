"""Настройка структурированных логов."""

import logging
import os
import sys

import structlog


def configure_logging() -> None:
    """Настраивает structlog по переменным LOG_FORMAT и LOG_LEVEL."""
    # Логгер проекта. Дочерние (penguins.flows.tasks, penguins.flows.summary)
    # наследуют его уровень и вывод.
    logger = logging.getLogger("penguins")
    logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    # Не передаём сообщения корневому логгеру, иначе строки напечатаются дважды.
    logger.propagate = False
    # Функцию вызывает каждый флоу, а вывод добавляем один раз.
    if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
        logger.addHandler(logging.StreamHandler(sys.stdout))

    # Для человека: текст, цветной только в настоящем терминале.
    renderer: structlog.typing.Processor = structlog.dev.ConsoleRenderer(
        colors=sys.stdout.isatty()
    )
    # Для программы: одна строка JSON на событие, кириллица остаётся читаемой.
    if os.getenv("LOG_FORMAT", "console") == "json":
        renderer = structlog.processors.JSONRenderer(ensure_ascii=False)

    structlog.configure(
        processors=[
            # Отбрасывает сообщения ниже LOG_LEVEL до остальной работы.
            structlog.stdlib.filter_by_level,
            # Добавляет общие поля, например имя запуска.
            structlog.contextvars.merge_contextvars,
            # Добавляет поле logger: из какого модуля сообщение.
            structlog.stdlib.add_logger_name,
            # Добавляет поле level.
            structlog.stdlib.add_log_level,
            # Время в UTC, чтобы сравнивать записи с разных серверов.
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            # Превращает ошибку в текст.
            structlog.processors.format_exc_info,
            # Всегда последний: превращает поля в строку.
            renderer,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
    )
