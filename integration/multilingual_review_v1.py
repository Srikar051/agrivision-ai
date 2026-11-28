"""Local multilingual review messages and fixed-text speech."""
import io
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

CATALOG = {'en': {'title': 'Crop image review', 'home': 'AgriVision home', 'pests': 'Pest detection', 'language': 'Language', 'photo': 'Crop-leaf photo', 'region': 'Region', 'draft': 'Request experimental Llama review', 'analyze': 'Analyze image', 'working': 'Analyzing image…', 'done': 'Analysis completed.', 'predictions': 'Candidate predictions', 'label': 'Model label', 'score': 'Model score', 'references': 'Reference information', 'review': 'Review notice', 'play': 'Prepare offline audio', 'ready': 'Audio ready. Press Play.', 'audio_error': 'Audio unavailable. Text remains available.', 'error': 'Analysis failed. Please retry.', 'no_reference': 'No matching reference is available for this class and region.', 'original': 'Original English research text; not translated.', 'notice': 'Experimental results are not confirmed diagnoses. Scores are uncalibrated. References cover 3 of 38 classes. Local applicability is unreviewed.', 'message': 'The image-model result has not been verified. Please provide a clear close-up of the affected leaf and a photo of the whole plant for review.', 'audio_scope': 'Audio reads only the fixed review notice, not the prediction, reference information or Llama draft.'}, 'te': {'title': 'పంట చిత్రం పరిశీలన', 'home': 'అగ్రివిజన్ ప్రధాన పేజీ', 'pests': 'పురుగుల గుర్తింపు', 'language': 'భాష', 'photo': 'పంట ఆకు చిత్రం', 'region': 'ప్రాంతం', 'draft': 'ప్రయోగాత్మక లామా సమీక్షను కోరండి', 'analyze': 'చిత్రాన్ని విశ్లేషించండి', 'working': 'చిత్రాన్ని విశ్లేషిస్తున్నాము…', 'done': 'విశ్లేషణ పూర్తయింది.', 'predictions': 'నమూనా అంచనాలు', 'label': 'నమూనా లేబుల్', 'score': 'నమూనా స్కోరు', 'references': 'ఆధార సమాచారం', 'review': 'పరిశీలన సందేశం', 'play': 'ఆఫ్\u200cలైన్ ఆడియో సిద్ధం చేయండి', 'ready': 'ఆడియో సిద్ధంగా ఉంది. ప్లే నొక్కండి.', 'audio_error': 'ఆడియో అందుబాటులో లేదు. వచనాన్ని చదవవచ్చు.', 'error': 'విశ్లేషణ విఫలమైంది. మళ్లీ ప్రయత్నించండి.', 'no_reference': 'ఈ తరగతికి, ప్రాంతానికి సరిపోలే ఆధార సమాచారం లేదు.', 'original': 'అసలు ఆంగ్ల పరిశోధన వచనం; అనువదించబడలేదు.', 'notice': 'ప్రయోగాత్మక ఫలితాలు నిర్ధారిత రోగనిర్ధారణలు కావు. స్కోర్లు క్రమాంకనం చేయబడలేదు. 38 తరగతుల్లో 3 తరగతులకు ఆధార సమాచారం ఉంది. స్థానిక అనుకూలత ఇంకా సమీక్షించబడలేదు.', 'message': 'చిత్ర నమూనా ఇచ్చిన ఫలితం ఇంకా నిర్ధారించబడలేదు. పరిశీలన కోసం ప్రభావిత ఆకు స్పష్టమైన దగ్గరి చిత్రం మరియు మొత్తం మొక్క చిత్రం అందించండి.', 'audio_scope': 'ఆడియో స్థిరమైన పరిశీలన సందేశాన్ని మాత్రమే చదువుతుంది. అంచనా, ఆధార సమాచారం లేదా లామా వచనాన్ని చదవదు.'}, 'hi': {'title': 'फसल की तस्वीर की समीक्षा', 'home': 'एग्रीविज़न मुख्य पृष्ठ', 'pests': 'कीट पहचान', 'language': 'भाषा', 'photo': 'फसल के पत्ते की तस्वीर', 'region': 'क्षेत्र', 'draft': 'प्रयोगात्मक लामा समीक्षा का अनुरोध करें', 'analyze': 'तस्वीर का विश्लेषण करें', 'working': 'तस्वीर का विश्लेषण हो रहा है…', 'done': 'विश्लेषण पूरा हुआ।', 'predictions': 'मॉडल के अनुमान', 'label': 'मॉडल लेबल', 'score': 'मॉडल स्कोर', 'references': 'संदर्भ जानकारी', 'review': 'समीक्षा संदेश', 'play': 'ऑफलाइन ऑडियो तैयार करें', 'ready': 'ऑडियो तैयार है। प्ले दबाएँ।', 'audio_error': 'ऑडियो उपलब्ध नहीं है। पाठ उपलब्ध है।', 'error': 'विश्लेषण विफल हुआ। फिर से प्रयास करें।', 'no_reference': 'इस श्रेणी और क्षेत्र के लिए मिलती हुई संदर्भ जानकारी उपलब्ध नहीं है।', 'original': 'मूल अंग्रेज़ी शोध पाठ; अनुवाद नहीं किया गया है।', 'notice': 'प्रयोगात्मक परिणाम पुष्टि किए हुए निदान नहीं हैं। स्कोर कैलिब्रेट नहीं किए गए हैं। 38 में से 3 श्रेणियों के संदर्भ उपलब्ध हैं। स्थानीय उपयुक्तता की समीक्षा बाकी है।', 'message': 'तस्वीर के मॉडल का परिणाम अभी सत्यापित नहीं हुआ है। समीक्षा के लिए प्रभावित पत्ते की स्पष्ट पास से ली गई तस्वीर और पूरे पौधे की तस्वीर दें।', 'audio_scope': 'ऑडियो केवल तय समीक्षा संदेश पढ़ता है। यह अनुमान, संदर्भ जानकारी या लामा का पाठ नहीं पढ़ता।'}}

router = APIRouter(tags=["multilingual-review"])

@router.get("/notice.wav")
def notice_audio(
    request: Request,
    language: Literal["en", "te", "hi"] = "en",
):
    if request.client is None or request.client.host not in (
        "127.0.0.1", "::1", "testclient"
    ):
        raise HTTPException(403, "Local access only")

    executable = shutil.which("espeak-ng")
    if not executable:
        raise HTTPException(503, "Offline speech engine unavailable")

    try:
        with tempfile.TemporaryDirectory(prefix="agrivision_voice_") as folder:
            output = Path(folder) / "notice.wav"
            process = subprocess.run(
                [executable, "-v", language, "-s", "145",
                 "-w", str(output), "--stdin"],
                input=CATALOG[language]["message"],
                text=True, encoding="utf-8",
                capture_output=True, timeout=20, check=False,
            )
            if process.returncode != 0 or not output.is_file():
                raise ValueError("Synthesis failed")
            if not 44 <= output.stat().st_size <= 2 * 1024 * 1024:
                raise ValueError("Invalid audio size")
            data = output.read_bytes()

        with wave.open(io.BytesIO(data), "rb") as audio:
            frames = audio.getnframes()
            if (
                audio.getnchannels() != 1
                or audio.getcomptype() != "NONE"
                or not 0 < frames / audio.getframerate() <= 120
                or len(audio.readframes(frames))
                != frames * audio.getsampwidth()
            ):
                raise ValueError("Invalid WAV")
    except (OSError, ValueError, wave.Error, EOFError,
            subprocess.TimeoutExpired):
        raise HTTPException(503, "Offline speech generation failed")

    return Response(
        data, media_type="audio/wav",
        headers={"Cache-Control": "no-store", "Content-Language": language},
    )
