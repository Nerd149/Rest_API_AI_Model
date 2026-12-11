from rest_framework import serializers


class MessageSerializer(serializers.Serializer):
    role = serializers.ChoiceField(choices=["system", "user", "assistant"])
    # str ou lista de partes OpenAI: [{"type": "text"|"image_url"|"video_url", ...}]
    content = serializers.JSONField()

    def validate_content(self, value):
        if isinstance(value, str):
            if not value.strip():
                raise serializers.ValidationError("Conteúdo vazio.")
            return value
        if isinstance(value, list) and value:
            for part in value:
                if not isinstance(part, dict) or part.get("type") not in (
                    "text", "image_url", "video_url",
                ):
                    raise serializers.ValidationError(
                        "Cada parte deve ser um objeto com type text, image_url ou video_url."
                    )
            return value
        raise serializers.ValidationError("Use string ou lista de partes.")


class ChatRequestSerializer(serializers.Serializer):
    # Forma completa
    messages = MessageSerializer(many=True, required=False)
    # Atalhos
    prompt = serializers.CharField(required=False, allow_blank=False)
    system = serializers.CharField(required=False, allow_blank=False)
    image_url = serializers.URLField(required=False)
    video_url = serializers.URLField(required=False)

    # Modo / geração
    enable_thinking = serializers.BooleanField(default=False)
    stream = serializers.BooleanField(default=False)
    max_tokens = serializers.IntegerField(min_value=1, max_value=81920, default=32768)

    # Overrides opcionais dos presets de amostragem
    temperature = serializers.FloatField(min_value=0, max_value=2, required=False)
    top_p = serializers.FloatField(min_value=0, max_value=1, required=False)
    top_k = serializers.IntegerField(min_value=0, required=False)
    min_p = serializers.FloatField(min_value=0, max_value=1, required=False)
    presence_penalty = serializers.FloatField(min_value=-2, max_value=2, required=False)
    repetition_penalty = serializers.FloatField(min_value=0, required=False)

    def validate(self, attrs):
        if not attrs.get("messages") and not attrs.get("prompt"):
            raise serializers.ValidationError("Envie 'messages' ou 'prompt'.")
        if attrs.get("messages") and attrs.get("prompt"):
            raise serializers.ValidationError("Use 'messages' ou 'prompt', não ambos.")
        return attrs
