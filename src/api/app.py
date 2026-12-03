import base64
import binascii
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import (
    FastAPI,
    File,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from src.api.pipeline import TrafficSignPipeline


WEB_INDEX_PATH = Path(__file__).resolve().parents[2] / 'web' / 'index.html'
VIDEO_DETECTION_CONFIDENCE = 0.3


class ImageRequest(BaseModel):
    image_base64: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.pipeline = TrafficSignPipeline(device='auto')
    yield


app = FastAPI(
    title='GTSRB Traffic Sign API',
    description='Phát hiện và phân loại biển báo giao thông từ ảnh.',
    lifespan=lifespan,
)


@app.get('/', include_in_schema=False)
async def web_index() -> FileResponse:
    return FileResponse(WEB_INDEX_PATH)


def get_pipeline(request: Request) -> TrafficSignPipeline:
    pipeline = getattr(request.app.state, 'pipeline', None)
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail='Pipeline chưa sẵn sàng.',
        )
    return pipeline


def predict_image(
    image_bytes: bytes,
    pipeline: TrafficSignPipeline,
) -> dict[str, object]:
    try:
        detections = pipeline.predict(image_bytes)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {'count': len(detections), 'detections': detections}


@app.post('/predict', summary='Dự đoán từ file ảnh upload')
async def predict_upload(
    request: Request,
    file: UploadFile = File(...),
) -> dict[str, object]:
    return predict_image(await file.read(), get_pipeline(request))


@app.post('/predict/json', summary='Dự đoán từ ảnh Base64 trong JSON')
async def predict_json(
    payload: ImageRequest,
    request: Request,
) -> dict[str, object]:
    try:
        image_bytes = base64.b64decode(payload.image_base64, validate=True)
    except (binascii.Error, ValueError) as error:
        raise HTTPException(
            status_code=422,
            detail='image_base64 phải là chuỗi Base64 hợp lệ.',
        ) from error
    return predict_image(image_bytes, get_pipeline(request))


@app.websocket('/ws/predict')
async def predict_video(websocket: WebSocket) -> None:
    await websocket.accept()
    pipeline = getattr(websocket.app.state, 'pipeline', None)
    if pipeline is None:
        await websocket.send_json({'error': 'Pipeline chưa sẵn sàng.'})
        await websocket.close(code=1013)
        return

    try:
        while True:
            frame = await websocket.receive_bytes()
            try:
                detections = await run_in_threadpool(
                    pipeline.predict,
                    frame,
                    confidence=VIDEO_DETECTION_CONFIDENCE,
                )
            except ValueError as error:
                await websocket.send_json({'error': str(error)})
                continue
            await websocket.send_json(
                {'count': len(detections), 'detections': detections}
            )
    except WebSocketDisconnect:
        return
