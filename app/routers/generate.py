"""Запуск фоновой генерации по документам через контрактный маршрут."""
from fastapi import APIRouter

from app.routers.jobs import create_document_job
from app.schemas.jobs import DocumentJobAccepted

router = APIRouter(tags=["jobs"])
router.add_api_route("/generate", create_document_job, methods=["POST"], status_code=202,
                     response_model=DocumentJobAccepted)
