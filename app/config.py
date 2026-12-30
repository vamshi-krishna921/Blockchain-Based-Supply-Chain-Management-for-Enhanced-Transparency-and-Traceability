import os


class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-change-in-prod")
    JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "dev-jwt-change-in-prod")
    JWT_ACCESS_TOKEN_EXPIRES = 3600
    JWT_REFRESH_TOKEN_EXPIRES = 86400 * 7
    SQLALCHEMY_DATABASE_URI = os.getenv("DATABASE_URL", "sqlite:///master.db")
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", "data/datasets")
    MODEL_FOLDER = os.getenv("MODEL_FOLDER", "data/models")
    PLOT_FOLDER = os.getenv("PLOT_FOLDER", "data/plots")
    MAX_CONTENT_LENGTH = 200 * 1024 * 1024
    CELERY_BROKER_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    CELERY_RESULT_BACKEND = CELERY_BROKER_URL
    WEB3_PROVIDER_URI = os.getenv("WEB3_PROVIDER_URI", "http://localhost:8545")
    CONTRACT_ADDRESS = os.getenv("CONTRACT_ADDRESS", "")
    CONTRACT_ABI_PATH = os.getenv("CONTRACT_ABI_PATH", "contracts/build/abi.json")
    ADMIN_PRIVATE_KEY = os.getenv("ADMIN_PRIVATE_KEY", "")
    ENABLE_DEMO_LOGIN = os.getenv("ENABLE_DEMO_LOGIN", "true").lower() in ("1", "true", "yes")
    FLASK_ENV = os.getenv("FLASK_ENV", "development")
