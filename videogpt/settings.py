INSTALLED_APPS = [
    "corsheaders",
    "channels",
    # other apps...
]

MIDDLEWARE = [
    "corsheaders.middleware.CorsMiddleware",
    "django.middleware.common.CommonMiddleware",  # optional but useful
]

CORS_ALLOW_ALL_ORIGINS = True

ASGI_APPLICATION = "asgi.application"

CHANNEL_LAYERS = {
    "default": {
        "BACKEND": "channels.layers.InMemoryChannelLayer",
    },
}