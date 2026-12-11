import json

from django.conf import settings
from django.http import StreamingHttpResponse
from openai import APIConnectionError, APIStatusError, APITimeoutError
from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from . import services
from .serializers import ChatRequestSerializer


def _upstream_error(exc: Exception) -> Response:
    if isinstance(exc, (APIConnectionError, APITimeoutError)):
        return Response({"detail": "Servidor do modelo indisponível."},
                        status=status.HTTP_503_SERVICE_UNAVAILABLE)
    if isinstance(exc, APIStatusError):
        return Response({"detail": "Erro no servidor do modelo.",
                         "upstream_status": exc.status_code},
                        status=status.HTTP_502_BAD_GATEWAY)
    raise exc


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _reasoning(obj):
    return getattr(obj, "reasoning_content", None) or getattr(obj, "reasoning", None)


class HealthView(APIView):
    permission_classes = []
    throttle_classes = []

    def get(self, request):
        return Response({"status": "ok"})


class ModelView(APIView):
    def get(self, request):
        try:
            upstream = services.get_client().models.list()
            models, ok = [m.id for m in upstream.data], True
        except (APIConnectionError, APITimeoutError, APIStatusError):
            models, ok = [], False
        return Response({
            "model": settings.QWEN_MODEL,
            "upstream_reachable": ok,
            "upstream_models": models,
        })


class ChatView(APIView):
    """POST /api/chat/ — texto, imagem ou vídeo; thinking opcional; SSE opcional."""

    def post(self, request):
        ser = ChatRequestSerializer(data=request.data)
        ser.is_valid(raise_exception=True)
        data = ser.validated_data

        messages = services.build_messages(data)
        params = services.build_params(data, messages)

        if data["stream"]:
            return self._stream(params)

        try:
            resp = services.chat(params)
        except Exception as exc:  # noqa: BLE001
            return _upstream_error(exc)

        choice = resp.choices[0]
        return Response({
            "content": choice.message.content,
            "reasoning": _reasoning(choice.message),
            "finish_reason": choice.finish_reason,
            "usage": resp.usage.model_dump() if resp.usage else None,
            "model": resp.model,
        })

    def _stream(self, params):
        def gen():
            try:
                for chunk in services.chat_stream(params):
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if _reasoning(delta):
                        yield _sse("reasoning", {"delta": _reasoning(delta)})
                    if delta.content:
                        yield _sse("content", {"delta": delta.content})
                    if chunk.choices[0].finish_reason:
                        yield _sse("done", {"finish_reason": chunk.choices[0].finish_reason})
            except Exception as exc:  # noqa: BLE001
                yield _sse("error", {"detail": type(exc).__name__})

        resp = StreamingHttpResponse(gen(), content_type="text/event-stream")
        resp["Cache-Control"] = "no-cache"
        resp["X-Accel-Buffering"] = "no"
        return resp
