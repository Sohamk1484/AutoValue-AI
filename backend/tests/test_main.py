
"""Automated tests for the AutoValue AI backend API."""

import unittest

from fastapi.testclient import TestClient

from backend.app.main import app


class MainAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_root_endpoint(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "application": "AutoValue AI",
                "message": "Backend is running.",
                "version": "0.1.0",
            },
        )

    def test_health_endpoint(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "status": "healthy",
                "application": "AutoValue AI",
            },
        )

    def test_uk_prediction_endpoint(self):
        payload = {
            "brand": "Audi",
            "model": "A1",
            "transmission": "Manual",
            "fuel_type": "Petrol",
            "vehicle_age": 3,
            "mileage": 15735,
            "engine_size": 1.4,
            "tax": 150.0,
            "mpg": 55.4,
        }

        response = self.client.post(
            "/api/v1/uk/predict",
            json=payload,
        )

        self.assertEqual(response.status_code, 200)

        result = response.json()

        self.assertEqual(result["market"], "UK")
        self.assertEqual(result["currency"], "GBP")
        self.assertEqual(
            result["model_name"],
            "Extra Trees Regressor",
        )
        self.assertIsInstance(result["predicted_price"], float)
        self.assertGreater(result["predicted_price"], 0)

    def test_uk_prediction_rejects_missing_required_fields(self):
        payload = {
            "brand": "Audi",
            "model": "A1",
        }

        response = self.client.post(
            "/api/v1/uk/predict",
            json=payload,
        )

        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
