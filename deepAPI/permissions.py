import hmac

from django.conf import settings
from rest_framework.permissions import BasePermission


class HasAPIKey(BasePermission):
    """Se API_KEY estiver definida no ambiente, exige o header X-API-Key."""

    def has_permission(self, request, view):
        expected = settings.API_KEY
        if not expected:
            return True
        provided = request.headers.get("X-API-Key", "")
        return hmac.compare_digest(provided, expected)
