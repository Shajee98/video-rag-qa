import os
from channels.routing import ProtocolTypeRouter, URLRouter
import routing

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "settings")

application = ProtocolTypeRouter({
    "websocket": URLRouter(routing.websocket_urlpatterns),
})