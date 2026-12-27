"""Automated tests for the NLTK FAQ preprocessing, cosine matching, and Flask API."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from faq_engine import FAQChatbotEngine
import app as flask_app


class TestFAQChatbotEngine(unittest.TestCase):
    """Verify NLTK preprocessing, cosine similarity ranking, and API behavior."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = FAQChatbotEngine(download_nltk=False)

    def test_preprocessing_pipeline(self) -> None:
        prep = self.engine.preprocess("My device won't turn on & isn't charging!")
        self.assertIn("not", prep.lemmatized_tokens)
        self.assertIn("device", prep.lemmatized_tokens)
        self.assertIn("charge", prep.lemmatized_tokens)
        self.assertNotIn("my", prep.filtered_tokens)

    def test_paraphrase_matching(self) -> None:
        cases = [
            ("where is my package right now?", "track_order"),
            ("how many days until delivery arrives?", "shipping_time"),
            ("my gadget won't power on or charge", "device_not_turning_on"),
            ("i forgot my login password", "reset_password"),
            ("how do i turn on two factor security", "two_factor_auth"),
            ("do you ship worldwide to other countries", "international_shipping"),
            ("can i cancel my purchase?", "cancel_modify_order"),
        ]
        for query, expected_intent in cases:
            with self.subTest(query=query):
                res = self.engine.ask(query)
                self.assertTrue(res["matched"], msg=f"Expected match for: {query}")
                self.assertEqual(res["intent"], expected_intent)
                self.assertGreater(res["cosine_similarity"], 0.15)

    def test_small_talk(self) -> None:
        greet = self.engine.ask("Hello!")
        self.assertTrue(greet["matched"])
        self.assertEqual(greet["match_type"], "small_talk")
        self.assertEqual(greet["intent"], "greeting")

        thanks = self.engine.ask("Thank you!")
        self.assertTrue(thanks["matched"])
        self.assertEqual(thanks["intent"], "thanks")

    def test_unrelated_query_fallback(self) -> None:
        res = self.engine.ask("How do I bake a chocolate banana cake?")
        self.assertFalse(res["matched"])
        self.assertEqual(res["match_type"], "fallback")
        self.assertGreater(len(res["suggestions"]), 0)
        self.assertIn("score_breakdown", res)
        self.assertEqual(len(res["score_breakdown"]["top_candidates"]), 3)

    def test_score_breakdown_on_faq_match(self) -> None:
        res = self.engine.ask("How can I track my package?")
        self.assertTrue(res["matched"])
        sb = res["score_breakdown"]
        expected = round(0.82 * sb["cosine_similarity"] + 0.18 * sb["token_coverage"], 4)
        self.assertAlmostEqual(res["confidence"], expected, places=3)
        self.assertEqual(len(sb["top_candidates"]), 3)
        self.assertIn("track", sb["matched_tokens"])

    def test_chat_calculations(self) -> None:
        arith = self.engine.ask("25 * 4 + 10")
        self.assertEqual(arith["match_type"], "calculation")
        self.assertEqual(arith["calculation"]["result"], "110")

        pct = self.engine.ask("15% of 200")
        self.assertEqual(pct["match_type"], "calculation")
        self.assertEqual(pct["calculation"]["result"], "30")

        disc = self.engine.ask("15% off $120")
        self.assertEqual(disc["match_type"], "calculation")
        self.assertEqual(disc["calculation"]["result"], "$102.00")

        ship_under = self.engine.ask("shipping cost for $40")
        self.assertEqual(ship_under["match_type"], "calculation")
        self.assertEqual(ship_under["calculation"]["result"], "$45.99")

        ship_free = self.engine.ask("shipping cost for $60")
        self.assertEqual(ship_free["match_type"], "calculation")
        self.assertEqual(ship_free["calculation"]["result"], "$60.00")

        emi = self.engine.ask("installment for $300 over 6 months")
        self.assertEqual(emi["match_type"], "calculation")
        self.assertEqual(emi["calculation"]["result"], "$50.00/mo")

        div_zero = self.engine.ask("10 / 0")
        self.assertEqual(div_zero["match_type"], "calculation")
        self.assertEqual(div_zero["calculation"]["result"], "Undefined")

    def test_faq_numbers_not_hijacked_by_calculator(self) -> None:
        res = self.engine.ask("How do I enable 2FA?")
        self.assertEqual(res["match_type"], "faq")
        self.assertEqual(res["intent"], "two_factor_auth")

    def test_add_faq_isolated_temp_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_faqs = Path(tmpdir) / "faqs.json"
            shutil.copy(Path("faqs.json"), temp_faqs)
            temp_engine = FAQChatbotEngine(faqs_path=temp_faqs, download_nltk=False)
            initial_count = len(temp_engine.faqs)

            created = temp_engine.add_faq(
                question="Do you offer student discounts?",
                answer="Yes, students get 15% off with a verified .edu email.",
                category="Payments & Pricing",
                keywords=["university", "college", "education"],
            )
            self.assertEqual(len(temp_engine.faqs), initial_count + 1)
            self.assertEqual(created["question"], "Do you offer student discounts?")

            res = temp_engine.ask("Is there a college student discount?")
            self.assertTrue(res["matched"])
            self.assertIn("15% off", res["answer"])

            saved = json.loads(temp_faqs.read_text(encoding="utf-8"))
            self.assertEqual(len(saved), initial_count + 1)


class TestFlaskEndpoints(unittest.TestCase):
    """Verify localhost HTTP routes and HTML index serving."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = flask_app.app.test_client()

    def test_index_served(self) -> None:
        with self.client.get("/") as resp:
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)
            self.assertIn("FAQ Support Chatbot", html)
            self.assertIn("/api/chat", html)

    def test_health_and_faqs_endpoints(self) -> None:
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.get_json()["status"], "ok")

        faqs = self.client.get("/api/faqs")
        self.assertEqual(faqs.status_code, 200)
        data = faqs.get_json()
        self.assertGreaterEqual(len(data["faqs"]), 24)
        self.assertIn("Orders & Shipping", data["categories"])

    def test_chat_endpoint(self) -> None:
        resp = self.client.post(
            "/api/chat",
            json={"question": "How long does shipping take?"},
        )
        self.assertEqual(resp.status_code, 200)
        payload = resp.get_json()
        self.assertTrue(payload["matched"])
        self.assertEqual(payload["intent"], "shipping_time")


if __name__ == "__main__":
    unittest.main(verbosity=2)
