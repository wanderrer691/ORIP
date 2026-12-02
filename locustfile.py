from locust import HttpUser, task, between


class WineQualityUser(HttpUser):
    # Симулируем случайную паузу между запросами реального пользователя
    wait_time = between(0.5, 2.0)

    @task(1)  # 10% от общего объема трафика
    def send_predict_request(self):
        # Эталонный штатный JSON-пакет данных (строка 0 из WineQt.csv)
        payload = {
            "fixed_acidity": 7.4,
            "volatile_acidity": 0.70,
            "citric_acid": 0.0,
            "residual_sugar": 1.9,
            "chlorides": 0.076,
            "free_sulfur_dioxide": 11.0,
            "total_sulfur_dioxide": 34.0,
            "density": 0.9978,
            "pH": 3.51,
            "sulphates": 0.56,
            "alcohol": 9.4
        }

        # Отправляем POST-запрос на эндпоинт инференса
        self.client.post("/v1/predict", json=payload)

    @task(9)  # 90% от общего объема трафика (имитация критического дрейфа)
    def send_drifted_request(self):
        # Формируем кардинально смещенный пакет данных (Data Drift)
        drifted_payload = {
            "fixed_acidity": 12.4,
            "volatile_acidity": 1.6,
            "citric_acid": 0.6,
            "residual_sugar": 12.0,
            "chlorides": 0.4,
            "free_sulfur_dioxide": 60.0,
            "total_sulfur_dioxide": 220.0,
            "density": 1.002,
            "pH": 3.8,
            "sulphates": 2.2,
            "alcohol": 15.0
        }

        # Отправляем POST-запрос со смещенными ковариатами
        self.client.post("/v1/predict", json=drifted_payload)
