# Project Argos

Sistema local de videovigilancia con reconocimiento facial en tiempo real,
control de acceso por camara y alertas opcionales por Telegram.

## Requisitos

- Windows 11
- Python 3.11
- GPU NVIDIA con CUDA disponible
- MediaMTX para recibir streams RTMP en `:1935`
- Larix Broadcaster o camaras RTMP en la misma LAN

## Instalacion

```powershell
.\.venv311\Scripts\python.exe -m pip install -r requirements.txt
.\.venv311\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Copiar `.env.example` a `.env` y ajustar streams RTMP y credenciales de Telegram si se usaran alertas.

## Validacion

```powershell
.\.venv311\Scripts\python.exe main.py check-env
.\.venv311\Scripts\python.exe -m unittest discover -s tests
```

`check-env` debe mostrar `CUDAExecutionProvider` en los providers de ONNX Runtime.

## Uso

Abrir dashboard:

```powershell
.\.venv311\Scripts\python.exe main.py dashboard
```

Registrar usuario desde camara local:

```powershell
.\.venv311\Scripts\python.exe main.py register --name "Nombre" --allowed-cameras cam_lobby,cam_entrada
```

Monitor RTMP con ventanas OpenCV:

```powershell
.\.venv311\Scripts\python.exe main.py monitor
```

## Documentacion

- [Guia de estructura del proyecto](docs/ESTRUCTURA_PROYECTO.md): arquitectura, modulos, flujos y mapa del repositorio para nuevos colaboradores.

## Arquitectura

- `config.py`: configuracion central y variables de entorno.
- `core/face_engine.py`: InsightFace, embeddings y comparacion coseno.
- `core/rtmp_capture.py`: captura RTMP con reconexion y bajo buffer.
- `core/live_pipeline.py`: captura, inferencia, anotacion y alertas por camara.
- `database/db_manager.py`: SQLite local para usuarios y embeddings.
- `gui/`: dashboard, registro y monitor.
- `tests/`: pruebas unitarias sin hardware externo.

## Versionamiento

No versionar `.env`, bases SQLite, modelos `.pt`/`.onnx`, entornos virtuales ni caches.
El archivo local `yolov8n.pt` debe existir en la raiz del proyecto para deteccion de personas.
