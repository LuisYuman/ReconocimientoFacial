# Project Argos — Guía de estructura del proyecto

Documento orientado a **nuevos desarrolladores** o colaboradores que necesiten entender cómo está organizado el código, qué hace cada parte y cómo encajan los flujos principales.

> **Tipo de sistema:** aplicación de escritorio en Python (Windows) para videovigilancia local con reconocimiento facial, detección de personas y alertas opcionales por Telegram.  
> **No es** una aplicación web con frontend/backend HTTP separados.

---

## Resumen en una frase

Argos recibe video por **RTMP** (vía MediaMTX), detecta personas con **YOLOv8**, identifica rostros con **InsightFace**, decide si cada persona está **autorizada en esa cámara** y muestra el resultado en un **dashboard Tkinter** o en ventanas **OpenCV**, con alertas opcionales a **Telegram**.

---

## Vista rápida del repositorio

```
PyCharmMiscProject/
│
├── main.py                 # Punto de entrada (CLI)
├── config.py               # Configuración central y variables de entorno
├── requirements.txt        # Dependencias pip (torch se instala aparte)
├── .env.example            # Plantilla de variables de entorno
├── README.md               # Instalación, requisitos y comandos de uso
├── yolov8n.pt              # Modelo YOLO (debe existir en la raíz)
│
├── core/                   # Lógica de negocio: video, IA, alertas, acceso
│   ├── face_engine.py      # InsightFace, embeddings, reconocimiento
│   ├── person_detector.py  # YOLOv8 — detección de personas
│   ├── live_pipeline.py    # Pipeline por cámara (captura + inferencia)
│   ├── rtmp_capture.py     # Hilo de captura RTMP con reconexión
│   ├── access_control.py   # Reglas AUTORIZADO / NO_AUTORIZADO / DESCONOCIDO
│   ├── alert_system.py     # Alertas Telegram (async, con cooldown)
│   └── windows_cuda.py     # Helper DLL CUDA en Windows
│
├── database/
│   └── db_manager.py       # SQLite: usuarios y embeddings faciales
│
├── gui/                    # Interfaz gráfica (Tkinter)
│   ├── dashboard.py        # Ventana principal y arranque de pipelines
│   ├── monitor_module.py   # Pestaña de monitor en vivo
│   └── enroll_module.py    # Pestaña de registro de usuarios
│
├── tests/                  # Pruebas unitarias (sin GPU ni RTMP real)
│
├── docs/
│   └── ESTRUCTURA_PROYECTO.md   # Este archivo
│
├── face_db.py              # ⚠️ LEGACY — no usar (ver sección “Código legado”)
├── detector.py             # ⚠️ LEGACY — no usar
│
├── database/argos.db       # Generado en runtime (no versionar)
├── .venv311/               # Entorno virtual recomendado (no versionar)
└── models/                 # Reservado para modelos locales (.gitkeep)
```

---

## Arquitectura general

| Concepto | Descripción |
|----------|-------------|
| **Estilo** | Monolito modular: un solo proceso Python con capas claras |
| **Capas** | `config` → `core` + `database` → `gui` / `main` |
| **Concurrencia** | Hilos por cámara (captura + inferencia) + lock compartido para modelos GPU |
| **Persistencia** | SQLite local (`database/argos.db`) |
| **Entrada de video** | Streams RTMP + cámara USB/local para registro |
| **Salida** | UI Tkinter, ventanas OpenCV (modo monitor) o Telegram |

### Diagrama de flujo (por cámara)

```
[Cámara / Larix] ──RTMP──► [MediaMTX :1935] ──► URL en config.py / .env
                                    │
                                    ▼
                    ┌───────────────────────────────┐
                    │   RtmpCaptureThread           │
                    │   OpenCV VideoCapture         │
                    │   cola pequeña (baja latencia)│
                    └───────────────┬───────────────┘
                                    ▼
                    ┌───────────────────────────────┐
                    │   CameraPipeline              │
                    │   1. YOLO → personas          │
                    │   2. InsightFace (cada N fr.) │
                    │   3. decide_access()          │
                    │   4. dibujar + alertas        │
                    └───────────────┬───────────────┘
                                    ▼
              ┌─────────────────────┴─────────────────────┐
              ▼                                           ▼
    [Ventanas OpenCV — modo monitor]          [Tkinter — dashboard]
              │                                           │
              └───────────────────┬───────────────────────┘
                                  ▼
                    [SQLite: usuarios + embeddings]
```

---

## Punto de entrada: `main.py`

Todos los modos se lanzan desde la raíz del proyecto:

| Comando | Qué hace |
|---------|----------|
| `python main.py check-env` | Comprueba Python, CUDA, ONNX Runtime y GPU |
| `python main.py dashboard` | Abre el dashboard gráfico (modo por defecto) |
| `python main.py monitor` | Monitor en ventanas OpenCV (sin Tkinter principal) |
| `python main.py register --name "..." --allowed-cameras cam_lobby,cam_entrada` | Registro por CLI con cámara local |

El dashboard y el monitor comparten la misma lógica de pipelines definida en `core/live_pipeline.py`.

---

## Módulos principales (qué leer primero)

### 1. `config.py` — Configuración central

- Carga `.env` con `python-dotenv`.
- Define URLs RTMP (`cam_lobby`, `cam_entrada`).
- Umbrales: similitud facial, cada cuántos frames se ejecuta InsightFace, tamaños de cola, reconexión RTMP.
- Credenciales Telegram y colores por estado de acceso.

**Variables de entorno:** ver `.env.example`.

---

### 2. `core/` — Núcleo del sistema

| Archivo | Responsabilidad |
|---------|-----------------|
| `face_engine.py` | Carga InsightFace (`buffalo_l`), genera embedding maestro al registrar (promedio de 3 fotos), compara por similitud coseno vectorizada |
| `person_detector.py` | Envuelve YOLOv8n para detectar solo la clase “persona” (COCO id 0) |
| `live_pipeline.py` | Orquesta captura + inferencia + anotación + alertas por `camera_id` |
| `rtmp_capture.py` | Hilo daemon que lee RTMP, reconecta con backoff y mantiene la cola al mínimo |
| `access_control.py` | Función pura `decide_access()`: traduce score + cámara permitida → estado |
| `alert_system.py` | Envía mensaje/foto a Telegram sin bloquear el hilo de inferencia |
| `windows_cuda.py` | En Windows, expone DLLs de PyTorch a ONNX Runtime |

**Estados de acceso (los que sí se asignan hoy):**

| Estado | Significado |
|--------|-------------|
| `AUTORIZADO` | Rostro reconocido y la cámara actual está en su lista permitida |
| `NO_AUTORIZADO` | Rostro reconocido pero en una cámara no permitida |
| `DESCONOCIDO` | Similitud por debajo del umbral o sin usuarios en BD |

> En `config.py` existe también el color `CUBIERTO`, pero **ningún módulo asigna ese estado todavía** (reservado para uso futuro, p. ej. rostro oculto).

---

### 3. `database/db_manager.py` — Persistencia

- Base de datos: **SQLite** en `database/argos.db`.
- Tabla única: `usuarios`.
- Guarda: nombre, embedding (BLOB), forma del vector, lista de cámaras permitidas (JSON), fecha de registro.
- Operaciones actuales: **crear** (`add_user`) y **listar** (`list_users`). No hay borrado ni edición en código.

Al iniciar, `FaceEngine` carga todos los usuarios en memoria y construye una matriz numpy `(N, 512)` para comparaciones rápidas.

---

### 4. `gui/` — Interfaz de operador

| Archivo | Responsabilidad |
|---------|-----------------|
| `dashboard.py` | Crea `FaceEngine`, `PersonDetector`, `AlertSystem`, arranca un `CameraPipeline` por cada RTMP y monta el `ttk.Notebook` |
| `monitor_module.py` | Muestra frames anotados (PIL → ImageTk) y métricas FPS / conexión |
| `enroll_module.py` | Formulario de nombre + checkboxes de cámaras + captura de 3 fotos con OpenCV |

La UI **no llama a ninguna API HTTP**: accede directamente a las instancias de `FaceEngine` y a `pipeline.latest_result()`.

---

### 5. `tests/` — Pruebas automatizadas

Cobertura actual (sin hardware externo):

- Matemática de embeddings y similitud coseno
- Reglas de `decide_access`
- Persistencia SQLite en directorio temporal
- Cooldown de alertas Telegram (sin enviar mensajes reales)

```powershell
.\.venv311\Scripts\python.exe -m unittest discover -s tests
```

---

## Stack tecnológico

| Área | Tecnología |
|------|------------|
| Lenguaje | Python 3.11 |
| Video | OpenCV |
| Detección personas | Ultralytics YOLOv8 (`yolov8n.pt`) |
| Reconocimiento facial | InsightFace (modelo `buffalo_l`, ONNX GPU) |
| Deep learning | PyTorch + CUDA 12.8 (instalación manual recomendada) |
| Base de datos | SQLite (stdlib) |
| GUI | Tkinter + Pillow |
| Alertas | python-telegram-bot |
| Streaming externo | MediaMTX (RTMP en puerto 1935) |

Versiones detalladas y pins: `requirements.txt` y el README de instalación.

---

## Flujo de registro de un usuario

1. Operador abre pestaña **Registro** (o usa CLI `register`).
2. Se capturan **3 fotos** con cámara local (frontal, perfil izq., perfil der.) — tecla ESPACIO.
3. `FaceEngine` extrae un embedding por foto y calcula un **embedding maestro** (media normalizada).
4. `DatabaseManager.add_user()` guarda nombre, vector y cámaras permitidas.
5. `FaceEngine.reload_users()` actualiza la matriz en memoria.

---

## Flujo de monitorización en vivo

1. Por cada entrada en `config.RTMP_STREAMS` se crea un `CameraPipeline`.
2. **Hilo captura:** lee frames RTMP → cola (tamaño 2, descarta viejos).
3. **Hilo inferencia:**
   - YOLO en cada frame (con `engine_lock`).
   - InsightFace cada `ARGOS_FACE_EVERY_N_FRAMES` frames.
   - Dibuja cajas y etiquetas según `config.COLORES`.
   - Si estado es `NO_AUTORIZADO` o `DESCONOCIDO` → `AlertSystem` (con cooldown).
4. UI hace polling cada ~100 ms y muestra el último frame anotado.

---

## Servicios externos necesarios

| Servicio | Rol | Notas |
|----------|-----|-------|
| **MediaMTX** | Recibe RTMP y republica streams | Debe estar en la misma LAN; URLs en `.env` |
| **Larix / cámaras RTMP** | Fuente de video | Opcional según despliegue |
| **Telegram Bot API** | Alertas con texto + captura | Opcional; requiere token y chat id en `.env` |
| **GPU NVIDIA + drivers CUDA** | Inferencia acelerada | Validar con `main.py check-env` |

---

## Configuración rápida

1. Copiar `.env.example` → `.env` y ajustar URLs RTMP y Telegram.
2. Instalar dependencias (ver `README.md`).
3. Colocar `yolov8n.pt` en la raíz del proyecto.
4. Ejecutar `python main.py check-env` y confirmar `CUDAExecutionProvider`.
5. Arrancar MediaMTX antes del dashboard o monitor.

---

## Código legado (no usar en desarrollo nuevo)

En la raíz existen dos archivos **anteriores** a la arquitectura actual. **No son importados** por `main.py`, `gui/` ni `core/`:

| Archivo | Sustituido por |
|---------|----------------|
| `face_db.py` | `database/db_manager.py` + `core/face_engine.py` (antes usaba pickle en `faces_db/`) |
| `detector.py` | `core/person_detector.py` |

Si vas a extender el proyecto, trabaja siempre en `core/`, `database/` y `gui/`.

---

## Qué no versionar (`.gitignore`)

- `.env`, entornos virtuales (`.venv`, `.venv311`)
- `database/*.db`
- `faces_db/`, modelos `*.pt` / `*.onnx` en algunos paths
- Cachés `__pycache__/`

---

## Mapa de dependencias entre módulos

```
main.py
  ├── config
  ├── database.db_manager
  └── core.*
        ├── face_engine ──► access_control, db_manager, windows_cuda
        ├── person_detector
        ├── live_pipeline ──► rtmp_capture, alert_system, face_engine
        └── alert_system

gui/dashboard.py
  ├── config
  ├── database.db_manager
  ├── core (face_engine, person_detector, live_pipeline, alert_system)
  ├── gui.monitor_module
  └── gui.enroll_module ──► face_engine
```

---

## Preguntas frecuentes para quien llega nuevo

**¿Dónde cambio las URLs de las cámaras?**  
`config.py` / variables `ARGOS_RTMP_CAM_*` en `.env`.

**¿Dónde ajusto el umbral de reconocimiento?**  
`ARGOS_FACE_THRESHOLD` (por defecto `0.45`) en `.env` o `config.py`.

**¿Cómo añado una tercera cámara?**  
Ampliar el diccionario `RTMP_STREAMS` en `config.py`, variable de entorno correspondiente, y la UI de registro tomará los ids de esa lista automáticamente.

**¿Hay API REST?**  
No. Todo es proceso local.

**¿Cómo borro un usuario registrado?**  
Hoy no hay comando ni pantalla; habría que extender `DatabaseManager` o editar SQLite manualmente.

---

## Lectura recomendada por rol

| Si eres… | Empieza por… |
|----------|----------------|
| DevOps / despliegue | `README.md`, `.env.example`, sección “Servicios externos” arriba |
| CV / ML | `core/face_engine.py`, `core/person_detector.py`, `requirements.txt` |
| Backend / datos | `database/db_manager.py`, `core/access_control.py` |
| UI / operador | `gui/dashboard.py`, `gui/monitor_module.py`, `gui/enroll_module.py` |
| QA | `tests/`, comandos en `README.md` |

---

## Mantenimiento del documento

Actualiza este archivo cuando:

- Se añadan módulos, cámaras o modos en `main.py`
- Cambie el esquema SQLite o los estados de acceso
- Se elimine o reemplace el código legado
- Se incorpore API, Docker o CI (hoy no existen)

*Última revisión alineada con la estructura del repositorio: mayo 2026.*
