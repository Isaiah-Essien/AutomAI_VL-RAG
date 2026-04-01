"""
Redcar Long-Term Summary API - Entry Point

Keep this file minimal: logging/environment + app factory.
"""
from app.app_factory import create_app

app = create_app()