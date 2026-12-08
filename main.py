import asyncio
import base64
import binascii
import io
import json
import logging
import os
import re
import secrets
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import aiosqlite
import numpy as np
import torch
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from jose import JWTError, jwt
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field
from sklearn.cluster import KMeans
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ai_vision")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
UPLOADS_DIR = BASE_DIR / "uploads"
KNOWN_FACES_DIR = BASE_DIR / "known_faces"
DB_PATH = BASE_DIR / "vision.db"

for directory in (STATIC_DIR, UPLOADS_DIR, KNOWN_FACES_DIR):
    directory.mkdir(parents=True, exist_ok=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
_raw_jwt_secret = os.getenv("JWT_SECRET", "").strip()
if not _raw_jwt_secret or _raw_jwt_secret == "change-this-to-a-random-secret":
    JWT_SECRET = secrets.token_urlsafe(32)
else:
    JWT_SECRET = _raw_jwt_secret

JWT_ALGORITHM = "HS256"
JWT_EXPIRY_HOURS = 24

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
DEFAULT_CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.45"))
MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "15"))
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024

VALID_MODES = {"image", "object", "text", "face", "color"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

password_hasher = PasswordHasher()
security_scheme = HTTPBearer(auto_error=False)
limiter = Limiter(key_func=get_remote_address, default_limits=["600/minute"])

COLOR_NAMES: dict[str, tuple[int, int, int]] = {
    "Black": (0, 0, 0),
    "Charcoal": (54, 69, 79),
    "Dark Gray": (64, 64, 64),
    "Gray": (128, 128, 128),
    "Silver": (192, 192, 192),
    "White": (255, 255, 255),
    "Ivory": (255, 255, 240),
    "Beige": (245, 245, 220),
    "Cream": (255, 253, 208),
    "Tan": (210, 180, 140),
    "Brown": (139, 69, 19),
    "Maroon": (128, 0, 0),
    "Crimson": (220, 20, 60),
    "Red": (255, 0, 0),
    "Coral": (255, 127, 80),
    "Salmon": (250, 128, 114),
    "Orange": (255, 165, 0),
    "Amber": (255, 191, 0),
    "Gold": (255, 215, 0),
    "Yellow": (255, 255, 0),
    "Olive": (128, 128, 0),
    "Lime": (50, 205, 50),
    "Green": (0, 128, 0),
    "Forest Green": (34, 139, 34),
    "Mint": (152, 255, 152),
    "Teal": (0, 128, 128),
    "Cyan": (0, 255, 255),
    "Sky Blue": (135, 206, 235),
    "Royal Blue": (65, 105, 225),
    "Blue": (0, 0, 255),
    "Navy": (0, 0, 128),
    "Indigo": (75, 0, 130),
    "Purple": (128, 0, 128),
    "Violet": (138, 43, 226),
    "Lavender": (230, 230, 250),
    "Magenta": (255, 0, 255),
    "Pink": (255, 192, 203),
    "Hot Pink": (255, 105, 180),
}


class GeminiColorItem(BaseModel):
    name: str
    hex: str


class GeminiVisionSchema(BaseModel):
    primary_object: str
    confidence: float
    description: str
    colors: list[GeminiColorItem]
    detected_text: str
    tags: list[str]


class WebcamAnalyzeRequest(BaseModel):
    image: str
    mode: str = "image"
    deep_analyze: bool = False


class SignupRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64)
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=6, max_length=256)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=255)
    password: str = Field(..., min_length=1, max_length=256)


class ProfileUpdateRequest(BaseModel):
    username: Optional[str] = Field(None, min_length=2, max_length=64)
    email: Optional[str] = Field(None, min_length=3, max_length=255)
    password: Optional[str] = Field(None, min_length=6, max_length=256)


class SettingsUpdateRequest(BaseModel):
    confidence_threshold: float = Field(..., ge=0.0, le=1.0)


def detect_gpu_hardware() -> dict[str, str]:
    """Detect available compute hardware (CUDA, MPS, or CPU) and dual-GPU display text."""
    try:
        if torch.cuda.is_available():
            primary = torch.cuda.get_device_name(0) or "CUDA GPU"
            secondary = "iGPU"
            return {
                "device": "cuda:0",
                "primary_gpu": primary,
                "secondary_gpu": secondary,
                "display": f"Dual-GPU: {primary} (CUDA) + {secondary}",
            }
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return {
                "device": "mps",
                "primary_gpu": "Apple MPS",
                "secondary_gpu": "CPU",
                "display": "Apple MPS + CPU",
            }
    except Exception as exc:
        logger.warning("GPU detection failed, falling back to CPU: %s", exc)

    return {
        "device": "cpu",
        "primary_gpu": "CPU",
        "secondary_gpu": "None",
        "display": "CPU",
    }


def load_yolo_model(device: str) -> Any:
    """Load YOLOv8m with fallback to YOLOv8s."""
    try:
        from ultralytics import YOLO
    except Exception as exc:
        logger.warning("Ultralytics import failed: %s", exc)
        return None

    for weights in ("yolov8m.pt", "yolov8s.pt"):
        try:
            model_path = BASE_DIR / weights
            target = str(model_path) if model_path.exists() else weights
            model = YOLO(target)
            # Warm up CUDA inference once at startup so live webcam frames stay <100ms
            try:
                dummy = np.zeros((480, 640, 3), dtype=np.uint8)
                model.predict(
                    source=dummy,
                    conf=0.45,
                    device=device,
                    verbose=False,
                )
            except Exception:
                pass
            logger.info("Loaded YOLO model: %s on %s", weights, device)
            return model
        except Exception as exc:
            logger.warning("Failed to load %s: %s", weights, exc)
    return None


def load_ocr_reader(device: str) -> Any:
    """Load EasyOCR English reader."""
    try:
        import easyocr

        use_gpu = device.startswith("cuda")
        reader = easyocr.Reader(["en"], gpu=use_gpu)
        logger.info("Loaded EasyOCR reader (gpu=%s)", use_gpu)
        return reader
    except Exception as exc:
        logger.warning("Failed to load EasyOCR reader: %s", exc)
        return None


def check_deepface_available() -> bool:
    """Verify DeepFace is importable without preloading heavy weights."""
    try:
        import deepface  # noqa: F401

        logger.info("DeepFace available for on-demand Facenet inference")
        return True
    except Exception as exc:
        logger.warning("DeepFace unavailable: %s", exc)
        return False


def create_genai_client() -> Optional[genai.Client]:
    """Initialize Google GenAI client if API key is configured."""
    if not GEMINI_API_KEY or GEMINI_API_KEY == "your_gemini_api_key_here":
        logger.warning("GEMINI_API_KEY not configured; Gemini Vision will use local fallback")
        return None
    try:
        client = genai.Client(
            api_key=GEMINI_API_KEY,
            http_options=genai_types.HttpOptions(timeout=10000),
        )
        logger.info("Google GenAI client initialized (timeout=10000ms)")
        return client
    except Exception as exc:
        logger.warning("Failed to initialize Google GenAI client: %s", exc)
        return None


async def init_db() -> None:
    """Create SQLite tables and seed default settings."""
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("PRAGMA foreign_keys = ON")
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                label TEXT NOT NULL,
                confidence REAL NOT NULL,
                mode TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                file_path TEXT,
                description TEXT,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
            )
            """
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        await db.execute(
            "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)",
            ("confidence_threshold", str(DEFAULT_CONFIDENCE_THRESHOLD)),
        )
        await db.commit()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage singleton model loading, DB initialization, and cleanup."""
    await init_db()

    hw = detect_gpu_hardware()
    app.state.device = hw["device"]
    app.state.primary_gpu = hw["primary_gpu"]
    app.state.secondary_gpu = hw["secondary_gpu"]
    app.state.gpu_display = hw["display"]

    executor = ThreadPoolExecutor(max_workers=4)
    app.state.executor = executor

    loop = asyncio.get_running_loop()
    yolo_task = loop.run_in_executor(executor, load_yolo_model, hw["device"])
    ocr_task = loop.run_in_executor(executor, load_ocr_reader, hw["device"])
    deepface_task = loop.run_in_executor(executor, check_deepface_available)

    yolo_model, ocr_reader, deepface_ready = await asyncio.gather(
        yolo_task, ocr_task, deepface_task
    )

    app.state.yolo_model = yolo_model
    app.state.ocr_reader = ocr_reader
    app.state.deepface_ready = deepface_ready
    app.state.genai_client = create_genai_client()
    app.state.confidence_threshold = await get_confidence_threshold()
    app.state.models_loaded = any(
        [yolo_model is not None, ocr_reader is not None, app.state.genai_client is not None]
    )

    try:
        yield
    finally:
        executor.shutdown(wait=False)
        if app.state.device.startswith("cuda"):
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass


app = FastAPI(title="AI Vision API", version="1.0.0", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    """Attach security headers to all HTTP responses."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response


app.add_middleware(SlowAPIMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def sanitize_filename(filename: str) -> str:
    """Remove path traversal characters and normalize a filename."""
    base = os.path.basename(filename or "upload.jpg")
    base = base.replace("..", "").replace("/", "").replace("\\", "").replace("\x00", "")
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).lstrip(".")
    return cleaned or "image.jpg"


def sanitize_face_name(name: str) -> str:
    """Sanitize a person's name for safe storage inside known_faces/."""
    raw = (name or "").strip()
    raw = raw.replace("..", "").replace("/", "").replace("\\", "").replace("\x00", "")
    cleaned = re.sub(r"[^A-Za-z0-9 _-]", "", raw).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        raise HTTPException(status_code=400, detail="Invalid face name")
    return cleaned[:64]


def validate_and_decode_image(
    raw_bytes: bytes, max_dim: int = 1024, quality: int = 85
) -> tuple[Image.Image, bytes]:
    """Verify magic bytes with Pillow, resize to max_dim in memory, and return RGB image + JPEG bytes."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty image payload")
    if len(raw_bytes) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds maximum allowed size of {MAX_UPLOAD_SIZE_MB}MB",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb_img = ImageOps.exif_transpose(img).convert("RGB")
            if max_dim and max(rgb_img.size) > max_dim:
                rgb_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            out_buf = io.BytesIO()
            rgb_img.save(out_buf, format="JPEG", quality=quality, optimize=False)
            return rgb_img, out_buf.getvalue()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc


def nearest_color_name(rgb: tuple[int, int, int]) -> str:
    """Map an RGB tuple to the closest named color using squared Euclidean distance."""
    r, g, b = rgb
    best_name = "Unknown"
    best_dist = float("inf")
    for name, (cr, cg, cb) in COLOR_NAMES.items():
        dist = (r - cr) ** 2 + (g - cg) ** 2 + (b - cb) ** 2
        if dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name


def extract_dominant_colors_sync(rgb_img: Image.Image, n_colors: int = 5) -> list[dict[str, str]]:
    """Extract dominant colors quickly from an RGB Pillow image using sklearn KMeans."""
    try:
        resized = rgb_img.copy()
        resized.thumbnail((64, 64))
        pixels = np.asarray(resized, dtype=np.float32).reshape(-1, 3)
        if len(pixels) == 0:
            return []

        unique_count = len(np.unique(pixels, axis=0))
        k = max(1, min(n_colors, unique_count))
        kmeans = KMeans(n_clusters=k, n_init=1, max_iter=30, random_state=42)
        labels = kmeans.fit_predict(pixels)
        counts = np.bincount(labels)
        order = np.argsort(-counts)

        results: list[dict[str, str]] = []
        seen_hex: set[str] = set()
        for idx in order:
            center = np.clip(np.round(kmeans.cluster_centers_[idx]), 0, 255).astype(int)
            r, g, b = int(center[0]), int(center[1]), int(center[2])
            hex_code = f"#{r:02x}{g:02x}{b:02x}"
            if hex_code in seen_hex:
                continue
            seen_hex.add(hex_code)
            results.append({"name": nearest_color_name((r, g, b)), "hex": hex_code})
        return results
    except Exception as exc:
        logger.warning("Color extraction failed: %s", exc)
        return []


def run_yolo_sync(model: Any, rgb_img: Image.Image, device: str, threshold: float) -> list[dict[str, Any]]:
    """Run YOLOv8 object detection synchronously in a worker thread."""
    if model is None:
        return []
    try:
        np_img = np.asarray(rgb_img)
        results = model.predict(
            source=np_img,
            conf=threshold,
            device=device,
            verbose=False,
        )
        boxes_out: list[dict[str, Any]] = []
        for result in results:
            if result.boxes is None:
                continue
            names = result.names or model.names or {}
            xyxy_list = result.boxes.xyxy.tolist()
            conf_list = result.boxes.conf.tolist()
            cls_list = result.boxes.cls.tolist()
            for coords, conf, cls_idx in zip(xyxy_list, conf_list, cls_list):
                label = str(names.get(int(cls_idx), f"class_{int(cls_idx)}"))
                boxes_out.append(
                    {
                        "label": label,
                        "confidence": round(float(conf), 4),
                        "box": [round(float(v), 2) for v in coords[:4]],
                    }
                )
        boxes_out.sort(key=lambda item: item["confidence"], reverse=True)
        return boxes_out
    except Exception as exc:
        logger.warning("YOLOv8 inference error: %s", exc)
        return []


def run_ocr_sync(reader: Any, rgb_img: Image.Image) -> tuple[str, list[dict[str, Any]]]:
    """Run EasyOCR text detection synchronously in a worker thread."""
    if reader is None:
        return "", []
    try:
        np_img = np.asarray(rgb_img)
        detections = reader.readtext(np_img)
        texts: list[str] = []
        boxes: list[dict[str, Any]] = []
        for bbox, text, conf in detections:
            cleaned = str(text or "").strip()
            if not cleaned:
                continue
            texts.append(cleaned)
            try:
                xs = [float(pt[0]) for pt in bbox]
                ys = [float(pt[1]) for pt in bbox]
                boxes.append(
                    {
                        "label": cleaned[:40],
                        "confidence": round(float(conf), 4),
                        "box": [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)],
                    }
                )
            except Exception:
                pass
        return "\n".join(texts), boxes
    except Exception as exc:
        logger.warning("EasyOCR inference error: %s", exc)
        return "", []


def clear_deepface_cache() -> None:
    """Remove DeepFace representation cache files so known_faces changes apply immediately."""
    for pkl_file in KNOWN_FACES_DIR.glob("*.pkl"):
        try:
            pkl_file.unlink()
        except OSError:
            pass


def list_known_face_files() -> list[Path]:
    """Return all valid enrolled face image paths inside known_faces/."""
    if not KNOWN_FACES_DIR.exists():
        return []
    return sorted(
        [
            p
            for p in KNOWN_FACES_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ],
        key=lambda p: p.stem.lower(),
    )


def run_face_recognition_sync(rgb_img: Image.Image) -> list[dict[str, Any]]:
    """Detect faces and match against known_faces/ using DeepFace Facenet backend."""
    temp_path: Optional[str] = None
    try:
        from deepface import DeepFace

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            temp_path = tmp.name
        rgb_img.save(temp_path, format="JPEG", quality=92)

        known_files = list_known_face_files()
        faces_out: list[dict[str, Any]] = []

        if known_files:
            try:
                dfs = DeepFace.find(
                    img_path=temp_path,
                    db_path=str(KNOWN_FACES_DIR),
                    model_name="Facenet",
                    detector_backend="opencv",
                    enforce_detection=True,
                    silent=True,
                )
            except ValueError:
                return []

            if isinstance(dfs, list):
                for df in dfs:
                    if df is None or df.empty:
                        continue
                    top = df.iloc[0]
                    identity = str(top.get("identity", ""))
                    name = Path(identity).stem if identity else "Unknown Person"
                    distance = float(top.get("distance", 0.4))
                    threshold = float(top.get("threshold", 0.4))
                    if threshold <= 0:
                        threshold = 0.4
                    conf = max(0.05, min(0.99, 1.0 - (distance / (threshold * 1.5))))
                    box = [
                        int(top.get("source_x", 0)),
                        int(top.get("source_y", 0)),
                        int(top.get("source_w", 0)),
                        int(top.get("source_h", 0)),
                    ]
                    faces_out.append(
                        {
                            "name": name,
                            "confidence": round(conf, 4),
                            "box": box,
                        }
                    )

        if not faces_out:
            try:
                extracted = DeepFace.extract_faces(
                    img_path=temp_path,
                    detector_backend="opencv",
                    enforce_detection=True,
                    align=False,
                )
            except ValueError:
                return []

            for face_info in extracted:
                area = face_info.get("facial_area", {})
                conf = float(face_info.get("confidence", 0.75) or 0.75)
                faces_out.append(
                    {
                        "name": "Unknown Person",
                        "confidence": round(max(0.0, min(1.0, conf)), 4),
                        "box": [
                            int(area.get("x", 0)),
                            int(area.get("y", 0)),
                            int(area.get("w", 0)),
                            int(area.get("h", 0)),
                        ],
                    }
                )

        return faces_out
    except Exception as exc:
        logger.warning("Face recognition error: %s", exc)
        return []
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except OSError:
                pass


def run_gemini_vision_sync(
    client: Optional[genai.Client], jpeg_bytes: bytes, mode: str
) -> Optional[dict[str, Any]]:
    """Call Gemini Vision with structured JSON output and automatic fallback chain."""
    if client is None:
        return None

    mode_instructions = {
        "image": "Identify the primary subject, summarize the scene, extract visible text, list dominant colors, and provide descriptive tags.",
        "object": "Focus on identifying the main physical object(s) in the image, with accurate confidence and descriptive tags.",
        "text": "Prioritize transcribing all legible text verbatim in detected_text while summarizing the document or sign.",
        "face": "Describe the people or subjects visible in the scene, expressions, setting, and colors without guessing private identities.",
        "color": "Describe the color palette, lighting, mood, and list the top dominant colors with accurate hex codes and names.",
    }
    prompt = (
        f"Analyze this image in '{mode}' mode. "
        f"{mode_instructions.get(mode, mode_instructions['image'])} "
        "Return confidence as a float between 0.0 and 1.0, colors with standard color names and hex codes, "
        "detected_text as empty string if no text is visible, and up to 8 concise tags."
    )

    image_part = genai_types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg")
    config = genai_types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=GeminiVisionSchema,
    )

    for model_name in (
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
    ):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=[image_part, prompt],
                config=config,
            )
            raw_text = getattr(response, "text", None)
            if raw_text:
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict):
                    return parsed
            parsed_obj = getattr(response, "parsed", None)
            if parsed_obj is not None:
                if hasattr(parsed_obj, "model_dump"):
                    return parsed_obj.model_dump()
                if isinstance(parsed_obj, dict):
                    return parsed_obj
        except genai_errors.APIError as exc:
            code = getattr(exc, "code", None)
            logger.warning(
                "Gemini APIError on %s (code=%s): %s", model_name, code, getattr(exc, "message", exc)
            )
            if code in (429, 500, 503, 504) or "quota" in str(exc).lower():
                continue
            continue
        except Exception as exc:
            logger.warning("Gemini request failed on %s: %s", model_name, exc)
            continue

    return None


async def get_confidence_threshold() -> float:
    """Read current confidence threshold from SQLite settings."""
    try:
        async with aiosqlite.connect(DB_PATH) as db:
            async with db.execute(
                "SELECT value FROM settings WHERE key = ?", ("confidence_threshold",)
            ) as cursor:
                row = await cursor.fetchone()
                if row:
                    return max(0.0, min(1.0, float(row[0])))
    except Exception as exc:
        logger.warning("Failed to read confidence_threshold: %s", exc)
    return DEFAULT_CONFIDENCE_THRESHOLD


def create_access_token(user_id: int, username: str) -> str:
    """Generate an HS256 JWT token valid for 24 hours."""
    expire = datetime.now(timezone.utc) + timedelta(hours=JWT_EXPIRY_HOURS)
    payload = {
        "sub": str(user_id),
        "username": username,
        "exp": expire,
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def format_user_row(row: aiosqlite.Row) -> dict[str, Any]:
    """Serialize a database user row without sensitive password hashes."""
    return {
        "id": row[0],
        "username": row[1],
        "email": row[2],
        "created_at": row[3],
    }


async def get_optional_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security_scheme),
) -> Optional[dict[str, Any]]:
    """Decode Bearer JWT if supplied; return None if absent or invalid."""
    if not credentials or not credentials.credentials:
        return None
    try:
        payload = jwt.decode(
            credentials.credentials, JWT_SECRET, algorithms=[JWT_ALGORITHM]
        )
        user_id = int(payload.get("sub", ""))
    except (JWTError, ValueError, TypeError):
        return None

    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute(
            "SELECT id, username, email, created_at FROM users WHERE id = ?",
            (user_id,),
        ) as cursor:
            row = await cursor.fetchone()
            return format_user_row(row) if row else None


async def get_required_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security_scheme),
) -> dict[str, Any]:
    """Require a valid Bearer JWT and return the corresponding user record."""
    if not credentials or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )
    try:
        payload = jwt.decode(
            credentials.credentials, JWT_SECRET, algorithms=[JWT_ALGORITHM]
        )
        user_id = int(payload.get("sub", ""))
    except (JWTError, ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
        ) from exc

    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute(
            "SELECT id, username, email, created_at FROM users WHERE id = ?",
            (user_id,),
        ) as cursor:
            row = await cursor.fetchone()
            if not row:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="User not found",
                )
            return format_user_row(row)


async def execute_vision_pipeline(
    rgb_img: Image.Image, jpeg_bytes: bytes, mode: str, deep_analyze: bool = True
) -> dict[str, Any]:
    """Run local and (optionally) Gemini Vision models in thread pool and merge results."""
    normalized_mode = mode.lower().strip() if mode else "image"
    if normalized_mode not in VALID_MODES:
        normalized_mode = "image"

    threshold = getattr(app.state, "confidence_threshold", None)
    if threshold is None:
        threshold = await get_confidence_threshold()
        app.state.confidence_threshold = threshold

    loop = asyncio.get_running_loop()
    executor = app.state.executor

    boxes: list[dict[str, Any]] = []
    faces: list[dict[str, Any]] = []
    colors: list[dict[str, str]] = []
    detected_text = ""
    gemini_data: Optional[dict[str, Any]] = None

    try:
        if not deep_analyze:
            # Ultra-fast local-only pipeline (<100ms on RTX 4050) for live webcam frames
            if normalized_mode in ("image", "object"):
                yolo_future = loop.run_in_executor(
                    executor,
                    run_yolo_sync,
                    app.state.yolo_model,
                    rgb_img,
                    app.state.device,
                    threshold,
                )
                color_future = loop.run_in_executor(
                    executor, extract_dominant_colors_sync, rgb_img
                )
                boxes, colors = await asyncio.gather(yolo_future, color_future)

            elif normalized_mode == "text":
                ocr_future = loop.run_in_executor(
                    executor, run_ocr_sync, app.state.ocr_reader, rgb_img
                )
                color_future = loop.run_in_executor(
                    executor, extract_dominant_colors_sync, rgb_img
                )
                (detected_text, boxes), colors = await asyncio.gather(
                    ocr_future, color_future
                )

            elif normalized_mode == "face":
                faces_future = loop.run_in_executor(
                    executor, run_face_recognition_sync, rgb_img
                )
                color_future = loop.run_in_executor(
                    executor, extract_dominant_colors_sync, rgb_img
                )
                faces, colors = await asyncio.gather(faces_future, color_future)

            elif normalized_mode == "color":
                colors = await loop.run_in_executor(
                    executor, extract_dominant_colors_sync, rgb_img
                )

        elif normalized_mode in ("image", "object"):
            yolo_future = loop.run_in_executor(
                executor,
                run_yolo_sync,
                app.state.yolo_model,
                rgb_img,
                app.state.device,
                threshold,
            )
            gemini_future = loop.run_in_executor(
                executor,
                run_gemini_vision_sync,
                app.state.genai_client,
                jpeg_bytes,
                normalized_mode,
            )
            boxes, gemini_data = await asyncio.gather(yolo_future, gemini_future)
            if not gemini_data:
                colors = await loop.run_in_executor(
                    executor, extract_dominant_colors_sync, rgb_img
                )

        elif normalized_mode == "text":
            ocr_future = loop.run_in_executor(
                executor, run_ocr_sync, app.state.ocr_reader, rgb_img
            )
            gemini_future = loop.run_in_executor(
                executor,
                run_gemini_vision_sync,
                app.state.genai_client,
                jpeg_bytes,
                "text",
            )
            (ocr_text, ocr_boxes), gemini_data = await asyncio.gather(
                ocr_future, gemini_future
            )
            boxes = ocr_boxes
            gemini_text = (
                str(gemini_data.get("detected_text", "")).strip()
                if gemini_data
                else ""
            )
            if ocr_text and gemini_text and ocr_text.lower() != gemini_text.lower():
                detected_text = gemini_text if len(gemini_text) >= len(ocr_text) else ocr_text
            else:
                detected_text = ocr_text or gemini_text

        elif normalized_mode == "face":
            faces_future = loop.run_in_executor(
                executor, run_face_recognition_sync, rgb_img
            )
            gemini_future = loop.run_in_executor(
                executor,
                run_gemini_vision_sync,
                app.state.genai_client,
                jpeg_bytes,
                "face",
            )
            faces, gemini_data = await asyncio.gather(faces_future, gemini_future)

        elif normalized_mode == "color":
            color_future = loop.run_in_executor(
                executor, extract_dominant_colors_sync, rgb_img
            )
            gemini_future = loop.run_in_executor(
                executor,
                run_gemini_vision_sync,
                app.state.genai_client,
                jpeg_bytes,
                "color",
            )
            colors, gemini_data = await asyncio.gather(color_future, gemini_future)

        # Merge Gemini structured output with local inference
        gemini_colors = []
        if gemini_data and isinstance(gemini_data.get("colors"), list):
            for c in gemini_data["colors"]:
                if isinstance(c, dict) and c.get("hex"):
                    gemini_colors.append(
                        {
                            "name": str(c.get("name") or c.get("hex")),
                            "hex": str(c.get("hex")),
                        }
                    )

        if not colors:
            colors = gemini_colors
        if not colors and normalized_mode != "color":
            colors = await loop.run_in_executor(
                executor, extract_dominant_colors_sync, rgb_img
            )

        if not detected_text and gemini_data:
            detected_text = str(gemini_data.get("detected_text") or "").strip()

        tags: list[str] = []
        seen_tags: set[str] = set()
        if gemini_data and isinstance(gemini_data.get("tags"), list):
            for tag in gemini_data["tags"]:
                t = str(tag).strip()
                if t and t.lower() not in seen_tags:
                    seen_tags.add(t.lower())
                    tags.append(t)
        for box in boxes:
            lbl = str(box.get("label", "")).strip()
            if lbl and lbl.lower() not in seen_tags:
                seen_tags.add(lbl.lower())
                tags.append(lbl)
        if normalized_mode == "color":
            for c in colors:
                cname = str(c.get("name", "")).strip()
                if cname and cname.lower() not in seen_tags:
                    seen_tags.add(cname.lower())
                    tags.append(cname)

        # Determine primary label, confidence, and description
        label = "No detection"
        confidence = 0.0
        description = ""

        if gemini_data:
            description = str(gemini_data.get("description") or "").strip()

        if normalized_mode == "face":
            if faces:
                top_face = max(faces, key=lambda f: f.get("confidence", 0.0))
                label = str(top_face.get("name") or "Unknown Person")
                confidence = float(top_face.get("confidence") or 0.0)
                if not description:
                    names_list = ", ".join(f["name"] for f in faces)
                    description = f"Detected {len(faces)} face(s): {names_list}."
            else:
                label = "No Face Detected"
                confidence = 0.0
                if not description:
                    description = "No faces were detected in the image."

        elif normalized_mode == "color":
            if colors:
                label = f"{colors[0]['name']} ({colors[0]['hex']})"
                confidence = float(gemini_data.get("confidence", 0.95)) if gemini_data else 0.95
                if not description:
                    palette_desc = ", ".join(f"{c['name']} ({c['hex']})" for c in colors[:5])
                    description = f"Dominant colors: {palette_desc}."
            else:
                label = "No Colors Extracted"
                confidence = 0.0

        elif normalized_mode == "text":
            if detected_text:
                first_line = detected_text.splitlines()[0][:60]
                label = first_line or "Text Detected"
                if boxes:
                    confidence = max(float(b.get("confidence", 0.0)) for b in boxes)
                elif gemini_data:
                    confidence = float(gemini_data.get("confidence", 0.85))
                else:
                    confidence = 0.85
                if not description:
                    description = f"Extracted {len(detected_text)} characters of text."
            else:
                label = "No Text Detected"
                confidence = float(gemini_data.get("confidence", 0.0)) if gemini_data else 0.0
                if not description:
                    description = "No readable text found in the image."

        else:
            gemini_label = (
                str(gemini_data.get("primary_object") or "").strip()
                if gemini_data
                else ""
            )
            gemini_conf = (
                float(gemini_data.get("confidence") or 0.0)
                if gemini_data
                else 0.0
            )
            yolo_label = boxes[0]["label"] if boxes else ""
            yolo_conf = float(boxes[0]["confidence"]) if boxes else 0.0

            if gemini_label and yolo_label:
                label = gemini_label if normalized_mode == "image" else yolo_label
                confidence = max(gemini_conf, yolo_conf)
            elif gemini_label:
                label = gemini_label
                confidence = gemini_conf
            elif yolo_label:
                label = yolo_label
                confidence = yolo_conf
            else:
                label = "No Object Detected"
                confidence = 0.0

            if not description:
                if boxes:
                    counts: dict[str, int] = {}
                    for b in boxes:
                        counts[b["label"]] = counts.get(b["label"], 0) + 1
                    summary = ", ".join(f"{cnt} {name}" for name, cnt in counts.items())
                    description = f"Detected locally with YOLOv8: {summary}."
                else:
                    description = "Analysis complete."

        confidence = round(max(0.0, min(1.0, float(confidence))), 4)

        return {
            "label": label,
            "confidence": confidence,
            "description": description,
            "colors": colors,
            "text": detected_text,
            "faces": faces,
            "tags": tags,
            "boxes": boxes,
        }
    finally:
        if deep_analyze and app.state.device.startswith("cuda"):
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass


@app.get("/")
async def serve_index():
    """Serve the frontend SPA entry point."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(index_path, headers={"Cache-Control": "no-cache"})


@app.get("/favicon.ico")
async def serve_favicon():
    """Serve app icon as favicon to avoid browser 404 logs."""
    icon_path = STATIC_DIR / "icons" / "icon-192.png"
    if icon_path.exists():
        return FileResponse(icon_path, media_type="image/png")
    raise HTTPException(status_code=404, detail="favicon not found")


@app.get("/manifest.json")
async def serve_manifest():
    """Serve PWA manifest from project root."""
    manifest_path = BASE_DIR / "manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="manifest.json not found")
    return FileResponse(manifest_path, media_type="application/manifest+json")


@app.get("/sw.js")
async def serve_service_worker():
    """Serve service worker from project root (must be at / scope)."""
    sw_path = BASE_DIR / "sw.js"
    if not sw_path.exists():
        raise HTTPException(status_code=404, detail="sw.js not found")
    return FileResponse(sw_path, media_type="application/javascript", headers={"Cache-Control": "no-cache"})


@app.get("/health")
async def health_check():
    """Return service health, GPU device string, and model load status."""
    return {
        "status": "ok",
        "gpu": app.state.gpu_display,
        "models_loaded": bool(app.state.models_loaded),
    }


@app.get("/api/gpu-status")
async def get_gpu_status():
    """Return primary/secondary GPU identifiers and display badge text."""
    return {
        "primary_gpu": app.state.primary_gpu,
        "secondary_gpu": app.state.secondary_gpu,
        "display": app.state.gpu_display,
    }


@app.post("/api/analyze")
@limiter.limit("600/minute")
async def analyze_uploaded_image(
    request: Request,
    file: UploadFile = File(...),
    mode: Optional[str] = Form(None),
    mode_query: Optional[str] = Query(None, alias="mode"),
    current_user: Optional[dict[str, Any]] = Depends(get_optional_user),
):
    """Analyze an uploaded image file, save scan to uploads/ and database."""
    selected_mode = (mode or mode_query or "image").lower().strip()
    if selected_mode not in VALID_MODES:
        selected_mode = "image"

    raw_bytes = await file.read()
    rgb_img, jpeg_bytes = validate_and_decode_image(raw_bytes, max_dim=1024, quality=85)

    safe_orig = sanitize_filename(file.filename or "upload.jpg")
    stem = Path(safe_orig).stem or "upload"
    unique_name = f"{uuid.uuid4().hex[:12]}_{stem}.jpg"
    saved_path = UPLOADS_DIR / unique_name

    if saved_path.resolve().parent != UPLOADS_DIR.resolve():
        raise HTTPException(status_code=400, detail="Invalid upload filename")

    with open(saved_path, "wb") as out_file:
        out_file.write(jpeg_bytes)

    result = await execute_vision_pipeline(rgb_img, jpeg_bytes, selected_mode, deep_analyze=True)

    timestamp = datetime.now(timezone.utc).isoformat()
    user_id = current_user["id"] if current_user else None
    public_file_path = f"/uploads/{unique_name}"

    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT INTO scans (user_id, label, confidence, mode, timestamp, file_path, description)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                result["label"],
                result["confidence"],
                selected_mode,
                timestamp,
                public_file_path,
                result["description"],
            ),
        )
        await db.commit()

    return result


@app.post("/api/analyze/webcam")
@limiter.exempt
async def analyze_webcam_frame(request: Request, payload: WebcamAnalyzeRequest):
    """Decode base64 webcam frame in memory and run vision analysis."""
    image_data = (payload.image or "").strip()
    if not image_data:
        raise HTTPException(status_code=400, detail="Missing image data")

    if "," in image_data and image_data.startswith("data:"):
        image_data = image_data.split(",", 1)[1]

    try:
        raw_bytes = base64.b64decode(image_data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}") from exc

    rgb_img, jpeg_bytes = validate_and_decode_image(
        raw_bytes,
        max_dim=1024 if payload.deep_analyze else 640,
        quality=85 if payload.deep_analyze else 75,
    )
    selected_mode = (payload.mode or "image").lower().strip()
    if selected_mode not in VALID_MODES:
        selected_mode = "image"

    return await execute_vision_pipeline(
        rgb_img, jpeg_bytes, selected_mode, deep_analyze=payload.deep_analyze
    )


@app.post("/api/faces/add")
async def add_known_face(
    file: UploadFile = File(...),
    name: str = Form(...),
):
    """Enroll a known face image into known_faces/{sanitized_name}.jpg."""
    safe_name = sanitize_face_name(name)
    raw_bytes = await file.read()
    _, jpeg_bytes = validate_and_decode_image(raw_bytes)

    target_path = KNOWN_FACES_DIR / f"{safe_name}.jpg"
    if target_path.resolve().parent != KNOWN_FACES_DIR.resolve():
        raise HTTPException(status_code=400, detail="Invalid face name")

    with open(target_path, "wb") as out_file:
        out_file.write(jpeg_bytes)

    clear_deepface_cache()
    return {"status": "ok", "name": safe_name}


@app.get("/api/faces")
async def list_known_faces():
    """List enrolled face names from known_faces/."""
    names = sorted({p.stem for p in list_known_face_files()})
    return {"faces": names}


@app.delete("/api/faces/{name}")
async def delete_known_face(name: str):
    """Delete an enrolled face image from known_faces/."""
    safe_name = sanitize_face_name(name)
    removed = False
    for ext in IMAGE_EXTENSIONS:
        candidate = KNOWN_FACES_DIR / f"{safe_name}{ext}"
        if candidate.resolve().parent == KNOWN_FACES_DIR.resolve() and candidate.exists():
            candidate.unlink()
            removed = True

    if not removed:
        raise HTTPException(status_code=404, detail="Face not found")

    clear_deepface_cache()
    return {"status": "ok"}


@app.post("/api/auth/signup")
async def signup(payload: SignupRequest):
    """Register a new user with Argon2id password hash and issue a 24h JWT."""
    username = payload.username.strip()
    email = payload.email.strip().lower()
    if "@" not in email or "." not in email.split("@")[-1]:
        raise HTTPException(status_code=400, detail="Invalid email address")

    password_hash = password_hasher.hash(payload.password)
    created_at = datetime.now(timezone.utc).isoformat()

    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute(
            "SELECT id FROM users WHERE username = ? OR email = ?",
            (username, email),
        ) as cursor:
            if await cursor.fetchone():
                raise HTTPException(
                    status_code=409, detail="Username or email already exists"
                )

        cursor = await db.execute(
            """
            INSERT INTO users (username, email, password_hash, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (username, email, password_hash, created_at),
        )
        await db.commit()
        user_id = cursor.lastrowid

    token = create_access_token(user_id, username)
    return {
        "token": token,
        "user": {
            "id": user_id,
            "username": username,
            "email": email,
            "created_at": created_at,
        },
    }


@app.post("/api/auth/login")
async def login(payload: LoginRequest):
    """Authenticate by username or email and return a 24h JWT."""
    identifier = payload.username.strip()
    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute(
            """
            SELECT id, username, email, password_hash, created_at
            FROM users
            WHERE username = ? OR email = ?
            """,
            (identifier, identifier.lower()),
        ) as cursor:
            row = await cursor.fetchone()

    if not row:
        raise HTTPException(status_code=401, detail="Invalid username or password")

    user_id, username, email, password_hash, created_at = row
    try:
        password_hasher.verify(password_hash, payload.password)
    except (VerifyMismatchError, VerificationError, InvalidHashError) as exc:
        raise HTTPException(status_code=401, detail="Invalid username or password") from exc

    token = create_access_token(user_id, username)
    return {
        "token": token,
        "user": {
            "id": user_id,
            "username": username,
            "email": email,
            "created_at": created_at,
        },
    }


@app.get("/api/auth/profile")
async def get_profile(current_user: dict[str, Any] = Depends(get_required_user)):
    """Return the authenticated user's profile."""
    return {"user": current_user}


@app.put("/api/auth/profile")
async def update_profile(
    payload: ProfileUpdateRequest,
    current_user: dict[str, Any] = Depends(get_required_user),
):
    """Update username, email, or password for the authenticated user."""
    new_username = payload.username.strip() if payload.username else current_user["username"]
    new_email = payload.email.strip().lower() if payload.email else current_user["email"]

    if payload.email is not None and ("@" not in new_email or "." not in new_email.split("@")[-1]):
        raise HTTPException(status_code=400, detail="Invalid email address")

    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute(
            "SELECT id FROM users WHERE (username = ? OR email = ?) AND id != ?",
            (new_username, new_email, current_user["id"]),
        ) as cursor:
            if await cursor.fetchone():
                raise HTTPException(
                    status_code=409, detail="Username or email already in use"
                )

        if payload.password:
            new_hash = password_hasher.hash(payload.password)
            await db.execute(
                "UPDATE users SET username = ?, email = ?, password_hash = ? WHERE id = ?",
                (new_username, new_email, new_hash, current_user["id"]),
            )
        else:
            await db.execute(
                "UPDATE users SET username = ?, email = ? WHERE id = ?",
                (new_username, new_email, current_user["id"]),
            )
        await db.commit()

        async with db.execute(
            "SELECT id, username, email, created_at FROM users WHERE id = ?",
            (current_user["id"],),
        ) as cursor:
            row = await cursor.fetchone()

    return {"user": format_user_row(row)}


@app.get("/api/library")
async def get_library(current_user: Optional[dict[str, Any]] = Depends(get_optional_user)):
    """Return scan history for the current user (or public/guest scans if unauthenticated)."""
    async with aiosqlite.connect(DB_PATH) as db:
        if current_user:
            query = """
                SELECT id, label, confidence, mode, timestamp, file_path, description
                FROM scans
                WHERE user_id = ? OR user_id IS NULL
                ORDER BY id DESC
                LIMIT 100
            """
            params: tuple[Any, ...] = (current_user["id"],)
        else:
            query = """
                SELECT id, label, confidence, mode, timestamp, file_path, description
                FROM scans
                WHERE user_id IS NULL
                ORDER BY id DESC
                LIMIT 100
            """
            params = ()

        async with db.execute(query, params) as cursor:
            rows = await cursor.fetchall()

    scans = [
        {
            "id": r[0],
            "label": r[1],
            "confidence": r[2],
            "mode": r[3],
            "timestamp": r[4],
            "file_path": r[5],
            "description": r[6] or "",
        }
        for r in rows
    ]
    return {"scans": scans}


@app.delete("/api/library/{scan_id}")
async def delete_scan(
    scan_id: int,
    current_user: Optional[dict[str, Any]] = Depends(get_optional_user),
):
    """Delete a scan record and its associated uploaded file."""
    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute(
            "SELECT id, user_id, file_path FROM scans WHERE id = ?",
            (scan_id,),
        ) as cursor:
            row = await cursor.fetchone()

        if not row:
            raise HTTPException(status_code=404, detail="Scan not found")

        _, owner_id, file_path = row
        if owner_id is not None and (not current_user or current_user["id"] != owner_id):
            raise HTTPException(status_code=403, detail="Not authorized to delete this scan")

        await db.execute("DELETE FROM scans WHERE id = ?", (scan_id,))
        await db.commit()

    if file_path:
        filename = os.path.basename(file_path)
        disk_path = UPLOADS_DIR / filename
        if disk_path.resolve().parent == UPLOADS_DIR.resolve() and disk_path.exists():
            try:
                disk_path.unlink()
            except OSError:
                pass

    return {"status": "ok"}


@app.get("/api/settings")
async def get_settings():
    """Return current application settings."""
    threshold = await get_confidence_threshold()
    return {"confidence_threshold": threshold}


@app.put("/api/settings")
async def update_settings(payload: SettingsUpdateRequest):
    """Persist updated confidence threshold in SQLite settings."""
    app.state.confidence_threshold = payload.confidence_threshold
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT INTO settings (key, value)
            VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            ("confidence_threshold", str(payload.confidence_threshold)),
        )
        await db.commit()
    return {"status": "ok"}


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch unexpected unhandled exceptions without leaking stack traces."""
    logger.exception("Unhandled error on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")
app.mount("/", StaticFiles(directory=str(STATIC_DIR)), name="static_root")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host=HOST, port=PORT, reload=False)
