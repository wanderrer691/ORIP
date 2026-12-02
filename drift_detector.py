import json

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset


# Признаки, которые принимает ONNX-модель WineQT
FEATURE_NAMES = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]


def load_reference_data():
    """Загружает эталонную обучающую выборку из Лабораторной работы №1."""
    dataset = pd.read_csv("data/WineQt.csv")
    return dataset[FEATURE_NAMES]


def build_current_slice(reference_data):
    """Имитирует срез продакшен-логов после стресс-теста Locust."""
    current_data = (
        reference_data
        .sample(n=300, random_state=42)
        .reset_index(drop=True)
        .copy()
    )

    # Вносим сильный сдвиг ковариат, имитируя аномальный трафик Locust
    current_data["fixed acidity"] = current_data["fixed acidity"] + 3.0
    current_data["volatile acidity"] = current_data["volatile acidity"] * 3.0
    current_data["citric acid"] = (
        current_data["citric acid"] + 0.5
    ).clip(upper=1.0)
    current_data["residual sugar"] = current_data["residual sugar"] * 5.0
    current_data["chlorides"] = current_data["chlorides"] * 3.0
    current_data["free sulfur dioxide"] = (
        current_data["free sulfur dioxide"] + 40.0
    )
    current_data["total sulfur dioxide"] = (
        current_data["total sulfur dioxide"] + 150.0
    )
    current_data["density"] = current_data["density"] + 0.01
    current_data["pH"] = current_data["pH"] + 0.7
    current_data["sulphates"] = current_data["sulphates"] * 2.5
    current_data["alcohol"] = current_data["alcohol"] + 4.0

    return current_data


def detect_drift():
    print("Инициализация математического аудита стабильности признаков...\n")

    reference_data = load_reference_data()
    current_data = build_current_slice(reference_data)

    # Инициализируем аналитический отчет Evidently AI для поиска дрейфа.
    # Для числовых признаков явно выбираем двухвыборочный тест
    # Колмогорова-Смирнова с порогом p-value = 0.05.
    drift_report = Report(metrics=[
        DataDriftPreset(num_method="ks", num_threshold=0.05)
    ])

    # Запускаем расчет статистических тестов (тест Колмогорова-Смирнова)
    snapshot = drift_report.run(
        reference_data=reference_data,
        current_data=current_data
    )

    return snapshot


if __name__ == "__main__":
    # Получаем рассчитанный отчет из функции
    report = detect_drift()

    # 1. Экспортируем интерактивный визуальный отчет в формате HTML
    report_html_path = "data_drift_report.html"
    report.save_html(report_html_path)
    print(
        "Успех: Визуальный отчет сгенерирован и сохранен по пути: "
        f"'{report_html_path}'"
    )

    # 2. Выгружаем данные отчета в плоский формат JSON
    report_json = json.loads(report.json())

    # Сводная метрика DriftedColumnsCount содержит количество и долю
    # сдрейфовавших признаков
    drift_summary = next(
        metric for metric in report_json["metrics"]
        if metric.get("metric_name", "").startswith("DriftedColumnsCount")
    )
    drift_metrics = drift_summary["value"]

    # Количество проанализированных признаков равно числу метрик ValueDrift
    value_drift_metrics = [
        metric for metric in report_json["metrics"]
        if metric.get("metric_name", "").startswith("ValueDrift")
    ]

    number_of_features = len(value_drift_metrics)
    number_of_drifted_features = int(drift_metrics["count"])
    share_of_drifted_features = float(drift_metrics["share"])

    print(f"Всего проанализировано признаков: {number_of_features}")
    print(
        "Количество признаков с зафиксированным дрейфом: "
        f"{number_of_drifted_features}"
    )
    print(
        "Доля сдрейфовавших признаков: "
        f"{share_of_drifted_features:.2%}"
    )

    # 3. Контур автоматического реагирования и алертинга
    ALERT_THRESHOLD = 0.50  # Порог срабатывания триггера - 50% фичей

    print("\nПроверка контура безопасности ИИ-системы...")
    if share_of_drifted_features >= ALERT_THRESHOLD:
        print("=" * 70)
        print(
            "!!! КРИТИЧЕСКИЙ АЛЕРТ: ОБНАРУЖЕН СДВИГ КОВАРИАТ "
            "(DATA DRIFT) !!!"
        )
        print(
            "ВНИМАНИЕ: Доля дефектных фичей "
            f"({share_of_drifted_features:.2%}) превысила порог "
            f"{ALERT_THRESHOLD:.2%}"
        )
        print(
            "Высокий риск молчаливого отказа (Silent Failure) модели "
            "в продакшене!"
        )
        print(
            "Рекомендация: Немедленно запустить конвейер Continuous "
            "Training для переобучения."
        )
        print("=" * 70)
    else:
        print(
            "Контур безопасности в норме. Распределение стабильно, "
            "инференс адекватен."
        )
