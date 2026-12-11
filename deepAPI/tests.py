from types import SimpleNamespace
from unittest.mock import patch

from rest_framework.test import APITestCase

from . import services


class ChatTests(APITestCase):
    def test_requires_prompt_or_messages(self):
        r = self.client.post("/api/chat/", {}, format="json")
        self.assertEqual(r.status_code, 400)

    def test_presets(self):
        msgs = services.build_messages({"prompt": "oi", "image_url": "http://x/y.png"})
        p = services.build_params({"enable_thinking": True, "max_tokens": 10}, msgs)
        self.assertEqual(p["temperature"], 0.6)  # thinking + visão

    @patch("deepAPI.services.chat")
    def test_chat_ok(self, mock_chat):
        mock_chat.return_value = SimpleNamespace(
            model="m",
            usage=None,
            choices=[SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content="olá"))],
        )
        r = self.client.post("/api/chat/", {"prompt": "oi"}, format="json")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["content"], "olá")
