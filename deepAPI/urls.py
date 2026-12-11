from django.urls import path

from .views import ChatView, HealthView, ModelView

app_name = "deepAPI"

urlpatterns = [
    path("health/", HealthView.as_view()),
    path("model/", ModelView.as_view()),
    path("chat/", ChatView.as_view()),
]
