from app.config import Config

try:
    from celery import Celery
    celery = Celery(
        "master_platform",
        broker=Config.CELERY_BROKER_URL,
        backend=Config.CELERY_RESULT_BACKEND,
    )
    celery.conf.update(task_track_started=True, task_time_limit=3600, task_soft_time_limit=3500)
except ImportError:
    celery = None
