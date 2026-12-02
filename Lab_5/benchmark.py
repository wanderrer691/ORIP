
import time
from openai import OpenAI

# Инициализируем клиент для взаимодействия с Ollama
client = OpenAI(
    base_url="http://127.0.0.1:11434/v1",
    api_key="ollama_local_secret"
)


def run_benchmark(prompt_text: str):
    """Функция профилирования временных характеристик инференса LLM"""

    print("--- ЗАПУСК ПРОФИЛИРОВАНИЯ ---")
    print(f"Длина входного промпта: {len(prompt_text)} символов.")

    # Фиксируем время отправки запроса
    start_time = time.time()

    stream = client.chat.completions.create(
        model="mlops-bot",
        messages=[
            {"role": "user", "content": prompt_text}
        ],
        stream=True
    )

    ttft = None
    token_count = 0

    # Обрабатываем входящий поток
    for chunk in stream:
        text_delta = chunk.choices[0].delta.content

        if text_delta:
            # Фиксируем время до первого текста
            if ttft is None:
                ttft = time.time() - start_time

            # Считаем полученные текстовые чанки
            token_count += 1

    # Завершаем измерения
    end_time = time.time()

    total_duration = end_time - start_time

    # Чистое время генерации
    decoding_duration = total_duration - (
        ttft if ttft is not None else 0
    )

    # Рассчитываем скорость генерации
    tokens_per_second = (
        token_count / decoding_duration
        if decoding_duration > 0 else 0
    )

    # Вывод результатов
    print(
        f"Метрика TTFT (Время до первого токена): "
        f"{ttft:.4f} сек."
        if ttft is not None
        else "Метрика TTFT: текст не получен."
    )

    print(
        f"Общее время генерации всего ответа: "
        f"{total_duration:.2f} сек."
    )

    print(
        f"Всего получено текстовых чанков: {token_count}"
    )

    print(
        f"Чистая скорость генерации: "
        f"{tokens_per_second:.2f} чанков/сек."
    )

    print("-" * 45 + "\n")

    return ttft, tokens_per_second, total_duration


if __name__ == "__main__":

    # Сценарий 1: Короткий контекст (~10 токенов)
    prompt_short = (
        "Привет! Назови три главных преимущества MLOps одной строкой."
    )

    # Сценарий 2: Средний контекст (~200 токенов)
    prompt_medium = (
        "Опиши подробно, как функционирует Feature Store "
        "в Enterprise-системах, "
        "используя следующие ключевые понятия: "
        + "Feast, Redis, ClickHouse, Registry, "
        "Materialization, Online Store. " * 30
    )

    # Сценарий 3: Длинный контекст (~2000 токенов)
    prompt_long = (
        "Проанализируй следующий длинный фрагмент "
        "технической документации, "
        "выдели ключевые архитектурные уязвимости "
        "и сформируй рекомендации: "
        + "Конвейер автоматизации сборки данных "
        "Continuous Training. "
        "Мониторинг инференса и детектирование Data Drift "
        "с помощью Evidently AI и Prometheus. "
        "Защита API, алгоритмы ограничения частоты "
        "запросов Token Bucket и JWT-аутентификация. " * 300
    )

    # Эксперимент 1
    print("=" * 60)
    print("ЭКСПЕРИМЕНТ 1: КОРОТКИЙ КОНТЕКСТ")
    print("=" * 60)

    run_benchmark(prompt_short)

    # Эксперимент 2
    print("=" * 60)
    print("ЭКСПЕРИМЕНТ 2: СРЕДНИЙ КОНТЕКСТ")
    print("=" * 60)

    run_benchmark(prompt_medium)

    # Эксперимент 3
    print("=" * 60)
    print("ЭКСПЕРИМЕНТ 3: ДЛИННЫЙ КОНТЕКСТ")
    print("=" * 60)

    run_benchmark(prompt_long)

    print(
        "Серия стресс-тестирования производительности "
        "успешно завершена."
    )
