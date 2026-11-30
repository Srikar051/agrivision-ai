
import base64
import io
import warnings

from pathlib import Path
from functools import lru_cache

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from PIL import Image, UnidentifiedImageError
from gtts import gTTS

from app.offline_speech_bridge import generate_safe_wav
from app.safe_prediction_advice import build_safe_prediction_advice
from app.safe_severity import build_safe_severity_view
from app.predictor import PlantDiseasePredictor, PredictionError
from app.recommendations import get_advice
from app.severity import estimate_visible_severity
from app.translations import UI_TEXT


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

app = FastAPI(
    title="AgriVision AI",
    version="0.3.0",
)

app.mount(
    "/static",
    StaticFiles(directory=ROOT / "static"),
    name="static",
)

templates = Jinja2Templates(directory=ROOT / "templates")

predictor = PlantDiseasePredictor()


# ============================================================
# IMAGE UPLOAD AND PROCESSING SAFETY LIMITS
# ============================================================

MAX_UPLOAD_BYTES = 8 * 1024 * 1024

MAX_IMAGE_WIDTH = 6000
MAX_IMAGE_HEIGHT = 6000
MAX_IMAGE_PIXELS = 20_000_000

ALLOWED_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
}

ALLOWED_IMAGE_FORMATS = {
    "JPEG",
    "PNG",
    "WEBP",
}


# ============================================================
# SPEECH LANGUAGES
# Telugu speech remains disabled intentionally.
# Telugu text recommendations remain available.
# ============================================================

SPEECH_LANGUAGES = {
    "en": "en",
    "hi": "hi",
    "bn": "bn",
    "gu": "gu",
    "kn": "kn",
    "ml": "ml",
    "mr": "mr",
    "pa": "pa",
    "ta": "ta",
}


# ============================================================
# LOCALIZED SPEECH MESSAGES
# ============================================================

SPEECH_MESSAGES = {
    "en": {
        "confidence": "The model confidence score is {score} percent.",
        "disclaimer": (
            "This is an AI-based preliminary estimate, not a confirmed "
            "diagnosis. Consult a local agricultural expert before making "
            "important crop treatment decisions."
        ),
    },
    "hi": {
        "confidence": "मॉडल का विश्वास स्कोर {score} प्रतिशत है।",
        "disclaimer": (
            "यह कृत्रिम बुद्धिमत्ता पर आधारित प्रारंभिक अनुमान है, "
            "पुष्ट निदान नहीं। फसल के उपचार से जुड़े महत्वपूर्ण निर्णय "
            "लेने से पहले स्थानीय कृषि विशेषज्ञ से सलाह लें।"
        ),
    },
    "bn": {
        "confidence": "মডেলের আত্মবিশ্বাসের স্কোর {score} শতাংশ।",
        "disclaimer": (
            "এটি কৃত্রিম বুদ্ধিমত্তার ভিত্তিতে করা একটি প্রাথমিক অনুমান, "
            "নিশ্চিত রোগনির্ণয় নয়। ফসলের চিকিৎসা সম্পর্কে গুরুত্বপূর্ণ "
            "সিদ্ধান্ত নেওয়ার আগে স্থানীয় কৃষি বিশেষজ্ঞের পরামর্শ নিন।"
        ),
    },
    "gu": {
        "confidence": "મોડલનો વિશ્વાસ સ્કોર {score} ટકા છે.",
        "disclaimer": (
            "આ કૃત્રિમ બુદ્ધિ પર આધારિત પ્રાથમિક અંદાજ છે, "
            "પુષ્ટિ થયેલું નિદાન નથી. પાકની સારવાર અંગે મહત્વપૂર્ણ "
            "નિર્ણયો લેતા પહેલાં સ્થાનિક કૃષિ નિષ્ણાતની સલાહ લો."
        ),
    },
    "kn": {
        "confidence": "ಮಾದರಿಯ ವಿಶ್ವಾಸದ ಅಂಕವು {score} ಪ್ರತಿಶತವಾಗಿದೆ.",
        "disclaimer": (
            "ಇದು ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ ಆಧಾರಿತ ಪ್ರಾಥಮಿಕ ಅಂದಾಜು ಮಾತ್ರ; "
            "ಖಚಿತ ರೋಗನಿರ್ಣಯವಲ್ಲ. ಬೆಳೆ ಚಿಕಿತ್ಸೆಯ ಕುರಿತು ಪ್ರಮುಖ ನಿರ್ಧಾರ "
            "ತೆಗೆದುಕೊಳ್ಳುವ ಮೊದಲು ಸ್ಥಳೀಯ ಕೃಷಿ ತಜ್ಞರನ್ನು ಸಂಪರ್ಕಿಸಿ."
        ),
    },
    "ml": {
        "confidence": "മോഡലിന്റെ വിശ്വാസനില {score} ശതമാനമാണ്.",
        "disclaimer": (
            "ഇത് കൃത്രിമബുദ്ധി അടിസ്ഥാനമാക്കിയുള്ള പ്രാഥമിക വിലയിരുത്തലാണ്, "
            "സ്ഥിരീകരിച്ച രോഗനിർണയമല്ല. വിളയുടെ ചികിത്സയെക്കുറിച്ച് "
            "പ്രധാന തീരുമാനങ്ങൾ എടുക്കുന്നതിന് മുമ്പ് പ്രാദേശിക കാർഷിക "
            "വിദഗ്ധന്റെ ഉപദേശം തേടുക."
        ),
    },
    "mr": {
        "confidence": "मॉडेलचा विश्वास गुण {score} टक्के आहे.",
        "disclaimer": (
            "हा कृत्रिम बुद्धिमत्तेवर आधारित प्राथमिक अंदाज आहे, "
            "निश्चित निदान नाही. पिकाच्या उपचाराबाबत महत्त्वाचे निर्णय "
            "घेण्यापूर्वी स्थानिक कृषी तज्ज्ञांचा सल्ला घ्या."
        ),
    },
    "pa": {
        "confidence": "ਮਾਡਲ ਦਾ ਭਰੋਸੇ ਦਾ ਸਕੋਰ {score} ਫ਼ੀਸਦੀ ਹੈ।",
        "disclaimer": (
            "ਇਹ ਨਕਲੀ ਬੁੱਧੀ 'ਤੇ ਆਧਾਰਿਤ ਮੁੱਢਲਾ ਅੰਦਾਜ਼ਾ ਹੈ, "
            "ਪੱਕੀ ਤਸ਼ਖ਼ੀਸ ਨਹੀਂ। ਫ਼ਸਲ ਦੇ ਇਲਾਜ ਬਾਰੇ ਮਹੱਤਵਪੂਰਨ ਫ਼ੈਸਲੇ "
            "ਲੈਣ ਤੋਂ ਪਹਿਲਾਂ ਸਥਾਨਕ ਖੇਤੀ ਮਾਹਿਰ ਦੀ ਸਲਾਹ ਲਵੋ।"
        ),
    },
    "ta": {
        "confidence": "மாதிரியின் நம்பிக்கை மதிப்பெண் {score} சதவீதம்.",
        "disclaimer": (
            "இது செயற்கை நுண்ணறிவை அடிப்படையாகக் கொண்ட ஆரம்பகட்ட "
            "மதிப்பீடு மட்டுமே; உறுதிப்படுத்தப்பட்ட நோயறிதல் அல்ல. "
            "பயிர் சிகிச்சை குறித்த முக்கிய முடிவுகளை எடுப்பதற்கு முன் "
            "உள்ளூர் வேளாண் நிபுணரின் ஆலோசனையைப் பெறவும்."
        ),
    },
}


# ============================================================
# SUPPORTED MODEL CLASSES
# ============================================================

SUPPORTED_CLASSES = {
    "Tomato_Early_Blight",
    "Tomato_Late_Blight",
    "Tomato_Healthy",
    "Potato_Early_Blight",
    "Potato_Late_Blight",
    "Potato_Healthy",
}


# ============================================================
# SPEECH REQUEST
# ============================================================

class SpeechRequest(BaseModel):
    class_name: str
    language: str
    score: float = Field(ge=0.0, le=1.0)


# ============================================================
# PAGE RENDERING
# ============================================================

def render_page(request, language="en", **kwargs):

    if language not in UI_TEXT:
        language = "en"

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "ui": UI_TEXT[language],
            "language": language,
            "speech_languages": SPEECH_LANGUAGES,
            **kwargs,
        },
    )


# ============================================================
# CACHED SPEECH GENERATION
# ============================================================

@lru_cache(maxsize=128)
def create_speech(text: str, language: str) -> bytes:

    """Generate and cache MP3 speech for a text-language combination."""

    buffer = io.BytesIO()

    speech = gTTS(
        text=text,
        lang=language,
        slow=False,
        timeout=(5, 20),
    )

    speech.write_to_fp(buffer)

    return buffer.getvalue()


# ============================================================
# HOME PAGE
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):

    return render_page(request)


# ============================================================
# IMAGE PREDICTION
# ============================================================

@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    file: UploadFile = File(...),
    language: str = Form("en"),
):

    if language not in UI_TEXT:
        language = "en"

    # --------------------------------------------------------
    # MODEL AVAILABILITY CHECK
    # --------------------------------------------------------

    if not predictor.ready:

        return render_page(
            request,
            language,
            error=UI_TEXT[language]["no_model"],
        )

    # --------------------------------------------------------
    # CONTENT TYPE VALIDATION
    # --------------------------------------------------------

    if file.content_type not in ALLOWED_TYPES:

        await file.close()

        return render_page(
            request,
            language,
            error="Please upload a JPG, PNG, or WEBP image.",
        )

    # --------------------------------------------------------
    # SECURE IMAGE UPLOAD
    # Read in bounded chunks and enforce the 8 MB limit.
    # --------------------------------------------------------

    content_buffer = bytearray()

    try:

        while True:

            chunk = await file.read(1024 * 1024)

            if not chunk:
                break

            content_buffer.extend(chunk)

            if len(content_buffer) > MAX_UPLOAD_BYTES:

                return render_page(
                    request,
                    language,
                    error="Image is too large. Maximum size is 8 MB.",
                )

    finally:

        await file.close()

    if not content_buffer:

        return render_page(
            request,
            language,
            error="The uploaded file is empty.",
        )

    content = bytes(content_buffer)

    # --------------------------------------------------------
    # IMAGE VALIDATION AND PREPROCESSING
    # --------------------------------------------------------

    try:

        with warnings.catch_warnings():

            # Treat decompression-bomb warnings as errors.
            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning,
            )

            # First pass: inspect image header and dimensions.
            image = Image.open(
                io.BytesIO(content)
            )

            if image.format not in ALLOWED_IMAGE_FORMATS:
                raise ValueError("Unsupported image format.")

            width, height = image.size

            if width <= 0 or height <= 0:
                raise ValueError("Invalid image dimensions.")

            if (
                width > MAX_IMAGE_WIDTH
                or height > MAX_IMAGE_HEIGHT
            ):
                raise ValueError("Image dimensions exceed the limit.")

            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError("Image contains too many pixels.")

            # Verify image integrity.
            image.verify()

            # Second pass: reopen image for preprocessing.
            image = Image.open(
                io.BytesIO(content)
            )

            if image.format not in ALLOWED_IMAGE_FORMATS:
                raise ValueError("Unsupported image format.")

            width, height = image.size

            if (
                width <= 0
                or height <= 0
                or width > MAX_IMAGE_WIDTH
                or height > MAX_IMAGE_HEIGHT
                or width * height > MAX_IMAGE_PIXELS
            ):
                raise ValueError("Image dimensions exceed the limit.")

            # Existing preprocessing pipeline.
            original, tensor = predictor.preprocess(image)

    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        OSError,
        ValueError,
    ):

        return render_page(
            request,
            language,
            error=(
                "Invalid or unsafe image. Please upload a valid "
                "JPG, PNG, or WEBP image within the allowed "
                "dimensions."
            ),
        )

    # --------------------------------------------------------
    # MODEL PREDICTION WITH ERROR HANDLING
    # --------------------------------------------------------

    try:

        results = predictor.predict(tensor)

        if not results:

            raise PredictionError(
                "The model returned no predictions."
            )

        top = results[0]

    except PredictionError as exc:

        print(f"Prediction error: {exc}")

        return render_page(
            request,
            language,
            error=(
                "We could not analyze this image. "
                "Please try another clear, well-lit crop image."
            ),
        )

    except Exception as exc:

        print(f"Unexpected prediction error: {exc}")

        return render_page(
            request,
            language,
            error=(
                "An unexpected error occurred during image analysis. "
                "Please try again."
            ),
        )

    # --------------------------------------------------------
    # CONFIDENCE WARNING
    # This is a UI threshold, not a calibrated probability.
    # --------------------------------------------------------

    low_confidence = top["score"] < 0.60

    # --------------------------------------------------------
    # LOCALIZED RECOMMENDATIONS
    # --------------------------------------------------------

    advice = build_safe_prediction_advice(
        language,
        top["class_name"],
        top["score"],
    )

    # --------------------------------------------------------
    # EXPERIMENTAL VISIBLE SEVERITY ESTIMATION
    # --------------------------------------------------------

    experimental_severity = estimate_visible_severity(
        original,
        top["class_name"],
    )

    severity = build_safe_severity_view(
        experimental_severity
    )

    # --------------------------------------------------------
    # GRAD-CAM EXPLAINABILITY
    # --------------------------------------------------------

    gradcam_data = None
    gradcam_error = None

    try:

        from app.gradcam import make_gradcam

        class_index = predictor.classes.index(
            top["class_name"]
        )

        overlay = make_gradcam(
            predictor.model,
            tensor,
            original,
            class_index,
            predictor.device,
        )

        buffer = io.BytesIO()

        overlay.save(
            buffer,
            format="JPEG",
            quality=88,
        )

        gradcam_data = base64.b64encode(
            buffer.getvalue()
        ).decode("ascii")

    except Exception as exc:

        gradcam_error = (
            "Grad-CAM could not be generated for this image."
        )

        print(f"Grad-CAM error: {exc}")

    # --------------------------------------------------------
    # ORIGINAL IMAGE PREVIEW
    # --------------------------------------------------------

    image_buffer = io.BytesIO()

    original.thumbnail((800, 800))

    original.save(
        image_buffer,
        format="JPEG",
        quality=88,
    )

    original_data = base64.b64encode(
        image_buffer.getvalue()
    ).decode("ascii")

    # --------------------------------------------------------
    # RETURN RESULTS
    # --------------------------------------------------------

    return render_page(
        request,
        language,
        results=results,
        top=top,
        low_confidence=low_confidence,
        advice=advice,
        severity=severity,
        leaf_previews=(
            {key: experimental_severity.get(key) for key in (
                "mask_image", "overlay_image", "damage_mask_image", "damage_overlay_image", "method",
            )}
            if isinstance(experimental_severity, dict) and experimental_severity.get("available")
            else {}
        ),
        original_data=original_data,
        gradcam_data=gradcam_data,
        gradcam_error=gradcam_error,
    )


# ============================================================
# MULTILINGUAL SPEECH ENDPOINT
# ============================================================

@app.post("/speech")
async def speech(payload: SpeechRequest):
    """Return offline speech containing only a fixed safety message."""

    if payload.language != "en":
        raise HTTPException(
            status_code=503,
            detail=(
                "Offline speech is currently available only in English. "
                "Other languages are disabled until their safety messages "
                "and offline voices are validated."
            ),
        )

    if payload.class_name not in SUPPORTED_CLASSES:
        raise HTTPException(
            status_code=400,
            detail="The requested plant class is not supported.",
        )

    # The browser-provided class and confidence are not trusted
    # to authorize agricultural recommendations.
    # The bridge accepts no client-supplied speech text.
    result = generate_safe_wav()

    if (
        result.status != "review_required"
        or result.advisory_authorized
        or result.media_type != "audio/wav"
        or not result.audio
    ):
        raise HTTPException(
            status_code=503,
            detail=(
                "Offline safety speech is temporarily unavailable. "
                "Your image prediction is unaffected."
            ),
        )

    return Response(
        content=result.audio,
        media_type="audio/wav",
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": (
                'inline; filename="agrivision_safety.wav"'
            ),
        },
    )


# AGRIVISION_MULTICROP_OPTIONAL_ROUTER_V1
# Experimental integration. Disabled unless explicitly configured.
# Existing six-class routes and models remain unchanged.

def _register_optional_multicrop_router():
    import importlib.util
    import os
    from pathlib import Path

    router_path = os.environ.get(
        "AGRIVISION_MULTICROP_ROUTER_PATH", ""
    ).strip()

    if not router_path:
        return

    path = Path(router_path).expanduser().resolve()

    if not path.is_file():
        raise RuntimeError(
            "Configured experimental router does not exist"
        )

    spec = importlib.util.spec_from_file_location(
        "agrivision_optional_multicrop_router",
        path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Cannot load configured experimental router"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    app.include_router(module.router)


_register_optional_multicrop_router()



# AGRIVISION_LLAMA_READINESS_V1
# Read-only internal endpoint. No model execution or farmer advice.
from integration.llama_readiness_router_v1 import router as llama_readiness_router
app.include_router(llama_readiness_router)


# AGRIVISION_INTERNAL_LLAMA_GENERATION_V1
import os as _agrivision_llama_os

if _agrivision_llama_os.getenv("AGRIVISION_ENABLE_INTERNAL_LLAMA") == "1":
    from integration.llama_generation_router_v1 import (
        router as _agrivision_llama_generation_router
    )
    app.include_router(_agrivision_llama_generation_router)


# AGRIVISION_EVIDENCE_ASSESSMENT_V1
from integration.evidence_assessment_router_v1 import (
    router as _agrivision_evidence_router
)
app.include_router(_agrivision_evidence_router)


# AGRIVISION_REGIONAL_COVERAGE_V1
from integration.regional_coverage_router_v1 import (
    router as _agrivision_regional_coverage_router
)
app.include_router(_agrivision_regional_coverage_router)


# AGRIVISION_OFFLINE_PIPELINE_V1
from integration.offline_pipeline_router_v1 import (
    router as offline_pipeline_router_v1,
)
app.include_router(offline_pipeline_router_v1)


# AGRIVISION_OFFLINE_IMAGE_V1
from integration.offline_image_router_v1 import (
    router as offline_image_router_v1,
)
app.include_router(offline_image_router_v1)


# AGRIVISION_PEST_ROUTER_V1
import os as _agrivision_pest_os

if _agrivision_pest_os.getenv("AGRIVISION_ENABLE_PESTS") == "1":
    from integration.pest_router_v1 import router as _agrivision_pest_router
    app.include_router(_agrivision_pest_router)
