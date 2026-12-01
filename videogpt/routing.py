from django.urls import re_path
from consumers import AIQueryConsumer

websocket_urlpatterns = [
    re_path(r"ws/query/$", AIQueryConsumer.as_asgi()),
]