
"""
AgriVision AI — Multilingual Disease Recommendations

Six model classes, ten languages.
Recommendations are stored locally; Google Translate is not required.

Public compatibility:
    get_advice(class_name, language="en")
    translate_text(text, language)
    LANGUAGE_CODES
    LANGUAGE_NAMES
    ADVICE
"""

# ============================================================
# SUPPORTED LANGUAGES
# ============================================================

LANGUAGE_CODES = {
    "en": "en",
    "hi": "hi",
    "te": "te",
    "ta": "ta",
    "bn": "bn",
    "gu": "gu",
    "kn": "kn",
    "ml": "ml",
    "mr": "mr",
    "pa": "pa",
}

LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "te": "Telugu",
    "ta": "Tamil",
    "bn": "Bengali",
    "gu": "Gujarati",
    "kn": "Kannada",
    "ml": "Malayalam",
    "mr": "Marathi",
    "pa": "Punjabi",
}


# ============================================================
# LOCALIZED RECOMMENDATION CONTENT
#
# Three recommendation types:
#   early   = possible early blight
#   late    = possible late blight
#   healthy = apparently healthy
#
# Each language contains its own crop names, titles and advice.
# ============================================================

LOCALIZED = {
    "en": {
        "potato": "Potato",
        "tomato": "Tomato",
        "early_title": "possible early blight",
        "late_title": "possible late blight",
        "healthy_title": "apparently healthy",
        "early": [
            "Remove severely affected leaves and dispose of them safely.",
            "Avoid overhead irrigation and prolonged leaf wetness.",
            "Consult a local agricultural expert about suitable disease management.",
        ],
        "late": [
            "Inspect nearby plants because this disease can spread rapidly in favorable conditions.",
            "Avoid handling wet plants and avoid overhead irrigation.",
            "Seek prompt advice from a local agricultural extension officer for confirmation and suitable control.",
        ],
        "healthy": [
            "Continue regular crop monitoring.",
            "Maintain appropriate irrigation, nutrition and field hygiene.",
            "Inspect new leaves regularly because an image cannot rule out every disease.",
        ],
    },

    "hi": {
        "potato": "आलू",
        "tomato": "टमाटर",
        "early_title": "अगेती झुलसा रोग की संभावना",
        "late_title": "पछेती झुलसा रोग की संभावना",
        "healthy_title": "पौधा स्वस्थ दिखाई दे रहा है",
        "early": [
            "बहुत अधिक प्रभावित पत्तियों को हटाकर सुरक्षित तरीके से नष्ट करें।",
            "ऊपर से सिंचाई करने और पत्तियों को लंबे समय तक गीला रखने से बचें।",
            "उचित रोग प्रबंधन के लिए स्थानीय कृषि विशेषज्ञ से सलाह लें।",
        ],
        "late": [
            "आसपास के पौधों की जाँच करें क्योंकि अनुकूल परिस्थितियों में यह रोग तेजी से फैल सकता है।",
            "गीले पौधों को छूने और ऊपर से सिंचाई करने से बचें।",
            "रोग की पुष्टि और उचित नियंत्रण के लिए स्थानीय कृषि विशेषज्ञ से शीघ्र सलाह लें।",
        ],
        "healthy": [
            "फसल की नियमित निगरानी जारी रखें।",
            "उचित सिंचाई, पोषण और खेत की स्वच्छता बनाए रखें।",
            "नई पत्तियों की नियमित जाँच करें क्योंकि तस्वीर से हर बीमारी का पता नहीं चलता।",
        ],
    },

    "te": {
        "potato": "బంగాళాదుంప",
        "tomato": "టమాటా",
        "early_title": "ఎర్లీ బ్లైట్ వ్యాధి ఉండే అవకాశం",
        "late_title": "లేట్ బ్లైట్ వ్యాధి ఉండే అవకాశం",
        "healthy_title": "ఆరోగ్యంగా కనిపిస్తోంది",
        "early": [
            "తీవ్రంగా ప్రభావితమైన ఆకులను తొలగించి సురక్షితంగా పారవేయండి.",
            "ఆకులపై నేరుగా నీరు చల్లడం మరియు ఆకులు ఎక్కువసేపు తడిగా ఉండటాన్ని నివారించండి.",
            "తగిన వ్యాధి నియంత్రణ కోసం స్థానిక వ్యవసాయ నిపుణుడిని సంప్రదించండి.",
        ],
        "late": [
            "ఈ వ్యాధి వేగంగా వ్యాపించవచ్చు కాబట్టి సమీపంలోని మొక్కలను కూడా పరిశీలించండి.",
            "తడి మొక్కలను తాకడం మరియు ఆకులపై నేరుగా నీరు చల్లడం నివారించండి.",
            "వ్యాధి నిర్ధారణ మరియు సరైన నియంత్రణ కోసం స్థానిక వ్యవసాయ నిపుణుడిని సంప్రదించండి.",
        ],
        "healthy": [
            "పంటను క్రమం తప్పకుండా పరిశీలించండి.",
            "సరైన నీటిపారుదల, పోషకాలు మరియు పొలం పరిశుభ్రతను పాటించండి.",
            "చిత్రం ద్వారా అన్ని వ్యాధులను గుర్తించడం సాధ్యం కాదు కాబట్టి కొత్త ఆకులను పరిశీలించండి.",
        ],
    },

    "ta": {
        "potato": "உருளைக்கிழங்கு",
        "tomato": "தக்காளி",
        "early_title": "முன்கருகல் நோய் இருக்கலாம்",
        "late_title": "தாமதக் கருகல் நோய் இருக்கலாம்",
        "healthy_title": "ஆரோக்கியமாகத் தெரிகிறது",
        "early": [
            "கடுமையாகப் பாதிக்கப்பட்ட இலைகளை அகற்றி பாதுகாப்பாக அப்புறப்படுத்தவும்.",
            "மேலிருந்து நீர் பாய்ச்சுவதையும் இலைகள் நீண்ட நேரம் ஈரமாக இருப்பதையும் தவிர்க்கவும்.",
            "சரியான நோய் மேலாண்மைக்கு உள்ளூர் வேளாண் நிபுணரின் ஆலோசனையைப் பெறவும்.",
        ],
        "late": [
            "சாதகமான சூழலில் இந்த நோய் வேகமாகப் பரவக்கூடும் என்பதால் அருகிலுள்ள செடிகளையும் பரிசோதிக்கவும்.",
            "ஈரமான செடிகளைக் கையாளுவதையும் இலைகளின் மீது நேரடியாக நீர் தெளிப்பதையும் தவிர்க்கவும்.",
            "நோயை உறுதிப்படுத்தவும் சரியான கட்டுப்பாட்டு முறைகளை அறியவும் உள்ளூர் வேளாண் நிபுணரை அணுகவும்.",
        ],
        "healthy": [
            "பயிரைத் தொடர்ந்து முறையாகக் கண்காணிக்கவும்.",
            "சரியான நீர்ப்பாசனம், ஊட்டச்சத்து மற்றும் வயல் சுகாதாரத்தைப் பராமரிக்கவும்.",
            "ஒரு படத்தால் எல்லா நோய்களையும் விலக்க முடியாது என்பதால் புதிய இலைகளையும் தொடர்ந்து பரிசோதிக்கவும்.",
        ],
    },

    "bn": {
        "potato": "আলু",
        "tomato": "টমেটো",
        "early_title": "আগাম ধসা রোগ হতে পারে",
        "late_title": "নাবি ধসা রোগ হতে পারে",
        "healthy_title": "গাছটি আপাতদৃষ্টিতে সুস্থ",
        "early": [
            "বেশি আক্রান্ত পাতাগুলি সরিয়ে নিরাপদে নষ্ট করুন।",
            "গাছের ওপর থেকে জল দেওয়া এবং পাতাকে দীর্ঘ সময় ভেজা রাখা এড়িয়ে চলুন।",
            "উপযুক্ত রোগ ব্যবস্থাপনার জন্য স্থানীয় কৃষি বিশেষজ্ঞের পরামর্শ নিন।",
        ],
        "late": [
            "অনুকূল পরিবেশে এই রোগ দ্রুত ছড়াতে পারে, তাই আশেপাশের গাছগুলিও পরীক্ষা করুন।",
            "ভেজা গাছ ধরবেন না এবং গাছের ওপর থেকে জল দেওয়া এড়িয়ে চলুন।",
            "রোগ নিশ্চিত করতে এবং উপযুক্ত নিয়ন্ত্রণের জন্য স্থানীয় কৃষি বিশেষজ্ঞের পরামর্শ নিন।",
        ],
        "healthy": [
            "নিয়মিত ফসল পর্যবেক্ষণ চালিয়ে যান।",
            "সঠিক সেচ, পুষ্টি এবং জমির পরিচ্ছন্নতা বজায় রাখুন।",
            "ছবি দিয়ে সব রোগ বাদ দেওয়া যায় না, তাই নতুন পাতাও নিয়মিত পরীক্ষা করুন।",
        ],
    },

    "gu": {
        "potato": "બટાકા",
        "tomato": "ટામેટા",
        "early_title": "અગાઉનો ઝાળનો રોગ હોઈ શકે છે",
        "late_title": "મોડી ઝાળનો રોગ હોઈ શકે છે",
        "healthy_title": "છોડ દેખાવમાં સ્વસ્થ છે",
        "early": [
            "વધુ અસરગ્રસ્ત પાંદડાં દૂર કરીને સુરક્ષિત રીતે નાશ કરો.",
            "છોડ પર ઉપરથી પાણી છાંટવાનું અને પાંદડાં લાંબા સમય સુધી ભીનાં રહેવાનું ટાળો.",
            "યોગ્ય રોગ વ્યવસ્થાપન માટે સ્થાનિક કૃષિ નિષ્ણાતની સલાહ લો.",
        ],
        "late": [
            "અનુકૂળ પરિસ્થિતિમાં આ રોગ ઝડપથી ફેલાઈ શકે છે, તેથી નજીકના છોડની પણ તપાસ કરો.",
            "ભીના છોડને સ્પર્શવાનું અને છોડ પર ઉપરથી પાણી છાંટવાનું ટાળો.",
            "રોગની પુષ્ટિ અને યોગ્ય નિયંત્રણ માટે સ્થાનિક કૃષિ નિષ્ણાતની સલાહ લો.",
        ],
        "healthy": [
            "પાકનું નિયમિત નિરીક્ષણ ચાલુ રાખો.",
            "યોગ્ય સિંચાઈ, પોષણ અને ખેતરની સ્વચ્છતા જાળવો.",
            "ચિત્રથી દરેક રોગને નકારી શકાય તેમ નથી, તેથી નવા પાંદડાંની પણ નિયમિત તપાસ કરો.",
        ],
    },

    "kn": {
        "potato": "ಆಲೂಗಡ್ಡೆ",
        "tomato": "ಟೊಮೇಟೊ",
        "early_title": "ಮುಂಗಾರು ಅಂಗಮಾರಿ ರೋಗ ಇರುವ ಸಾಧ್ಯತೆ",
        "late_title": "ತಡ ಅಂಗಮಾರಿ ರೋಗ ಇರುವ ಸಾಧ್ಯತೆ",
        "healthy_title": "ಆರೋಗ್ಯವಾಗಿರುವಂತೆ ಕಾಣುತ್ತದೆ",
        "early": [
            "ತೀವ್ರವಾಗಿ ಬಾಧಿತವಾದ ಎಲೆಗಳನ್ನು ತೆಗೆದು ಸುರಕ್ಷಿತವಾಗಿ ವಿಲೇವಾರಿ ಮಾಡಿ.",
            "ಮೇಲಿನಿಂದ ನೀರು ಹಾಯಿಸುವುದನ್ನು ಮತ್ತು ಎಲೆಗಳು ದೀರ್ಘಕಾಲ ಒದ್ದೆಯಾಗಿರುವುದನ್ನು ತಪ್ಪಿಸಿ.",
            "ಸೂಕ್ತ ರೋಗ ನಿರ್ವಹಣೆಗಾಗಿ ಸ್ಥಳೀಯ ಕೃಷಿ ತಜ್ಞರನ್ನು ಸಂಪರ್ಕಿಸಿ.",
        ],
        "late": [
            "ಅನುಕೂಲಕರ ಪರಿಸ್ಥಿತಿಯಲ್ಲಿ ಈ ರೋಗ ವೇಗವಾಗಿ ಹರಡಬಹುದು; ಆದ್ದರಿಂದ ಹತ್ತಿರದ ಸಸ್ಯಗಳನ್ನೂ ಪರಿಶೀಲಿಸಿ.",
            "ಒದ್ದೆಯಾದ ಸಸ್ಯಗಳನ್ನು ಮುಟ್ಟುವುದನ್ನು ಮತ್ತು ಮೇಲಿನಿಂದ ನೀರು ಹಾಯಿಸುವುದನ್ನು ತಪ್ಪಿಸಿ.",
            "ರೋಗದ ದೃಢೀಕರಣ ಮತ್ತು ಸೂಕ್ತ ನಿಯಂತ್ರಣಕ್ಕಾಗಿ ಸ್ಥಳೀಯ ಕೃಷಿ ತಜ್ಞರ ಸಲಹೆ ಪಡೆಯಿರಿ.",
        ],
        "healthy": [
            "ಬೆಳೆಯನ್ನು ನಿಯಮಿತವಾಗಿ ಪರಿಶೀಲಿಸುತ್ತಿರಿ.",
            "ಸರಿಯಾದ ನೀರಾವರಿ, ಪೋಷಕಾಂಶ ಮತ್ತು ಹೊಲದ ಸ್ವಚ್ಛತೆಯನ್ನು ಕಾಪಾಡಿಕೊಳ್ಳಿ.",
            "ಚಿತ್ರದಿಂದ ಎಲ್ಲ ರೋಗಗಳನ್ನೂ ತಳ್ಳಿಹಾಕಲು ಸಾಧ್ಯವಿಲ್ಲ; ಹೊಸ ಎಲೆಗಳನ್ನೂ ಪರಿಶೀಲಿಸಿ.",
        ],
    },

    "ml": {
        "potato": "ഉരുളക്കിഴങ്ങ്",
        "tomato": "തക്കാളി",
        "early_title": "ആദ്യകാല ഇലപ്പുള്ളി രോഗം ഉണ്ടാകാം",
        "late_title": "വൈകിയുള്ള ഇലപ്പൊള്ളൽ രോഗം ഉണ്ടാകാം",
        "healthy_title": "ആരോഗ്യകരമായി കാണപ്പെടുന്നു",
        "early": [
            "രൂക്ഷമായി ബാധിച്ച ഇലകൾ നീക്കം ചെയ്ത് സുരക്ഷിതമായി നശിപ്പിക്കുക.",
            "മുകളിൽ നിന്ന് വെള്ളമൊഴിക്കുന്നതും ഇലകൾ ദീർഘനേരം നനഞ്ഞിരിക്കുന്നതും ഒഴിവാക്കുക.",
            "രോഗനിയന്ത്രണത്തിന് അനുയോജ്യമായ മാർഗങ്ങൾ അറിയാൻ പ്രാദേശിക കാർഷിക വിദഗ്ധനെ സമീപിക്കുക.",
        ],
        "late": [
            "അനുകൂല സാഹചര്യങ്ങളിൽ രോഗം വേഗത്തിൽ പടരാം; അതിനാൽ സമീപത്തെ ചെടികളും പരിശോധിക്കുക.",
            "നനഞ്ഞ ചെടികൾ കൈകാര്യം ചെയ്യുന്നതും ഇലകൾക്ക് മുകളിൽ നിന്ന് വെള്ളമൊഴിക്കുന്നതും ഒഴിവാക്കുക.",
            "രോഗം സ്ഥിരീകരിക്കാനും അനുയോജ്യമായ നിയന്ത്രണ മാർഗങ്ങൾ അറിയാനും പ്രാദേശിക കാർഷിക വിദഗ്ധനെ സമീപിക്കുക.",
        ],
        "healthy": [
            "വിള നിരന്തരം പരിശോധിക്കുക.",
            "ശരിയായ ജലസേചനം, പോഷണം, കൃഷിയിട ശുചിത്വം എന്നിവ ഉറപ്പാക്കുക.",
            "ഒരു ചിത്രത്തിലൂടെ എല്ലാ രോഗങ്ങളും ഒഴിവാക്കാനാവില്ല; പുതിയ ഇലകളും പതിവായി പരിശോധിക്കുക.",
        ],
    },

    "mr": {
        "potato": "बटाटा",
        "tomato": "टोमॅटो",
        "early_title": "लवकर येणारा करपा रोग असण्याची शक्यता",
        "late_title": "उशिराचा करपा रोग असण्याची शक्यता",
        "healthy_title": "पीक वरकरणी निरोगी दिसते",
        "early": [
            "जास्त बाधित पाने काढून सुरक्षितपणे नष्ट करा.",
            "वरून पाणी देणे आणि पाने दीर्घकाळ ओली राहणे टाळा.",
            "योग्य रोग व्यवस्थापनासाठी स्थानिक कृषी तज्ज्ञांचा सल्ला घ्या.",
        ],
        "late": [
            "अनुकूल परिस्थितीत हा रोग वेगाने पसरू शकतो, त्यामुळे जवळच्या झाडांचीही तपासणी करा.",
            "ओल्या झाडांना हात लावणे आणि वरून पाणी देणे टाळा.",
            "रोगाची खात्री आणि योग्य नियंत्रणासाठी स्थानिक कृषी तज्ज्ञांचा लवकर सल्ला घ्या.",
        ],
        "healthy": [
            "पिकाची नियमित तपासणी सुरू ठेवा.",
            "योग्य सिंचन, पोषण आणि शेताची स्वच्छता राखा.",
            "एका चित्रावरून सर्व रोग नाकारता येत नाहीत, त्यामुळे नवीन पानांचीही तपासणी करा.",
        ],
    },

    "pa": {
        "potato": "ਆਲੂ",
        "tomato": "ਟਮਾਟਰ",
        "early_title": "ਅਗੇਤਾ ਝੁਲਸ ਰੋਗ ਹੋਣ ਦੀ ਸੰਭਾਵਨਾ",
        "late_title": "ਪਛੇਤਾ ਝੁਲਸ ਰੋਗ ਹੋਣ ਦੀ ਸੰਭਾਵਨਾ",
        "healthy_title": "ਬੂਟਾ ਦੇਖਣ ਵਿੱਚ ਸਿਹਤਮੰਦ ਹੈ",
        "early": [
            "ਜ਼ਿਆਦਾ ਪ੍ਰਭਾਵਿਤ ਪੱਤਿਆਂ ਨੂੰ ਹਟਾ ਕੇ ਸੁਰੱਖਿਅਤ ਢੰਗ ਨਾਲ ਨਸ਼ਟ ਕਰੋ।",
            "ਉੱਪਰੋਂ ਪਾਣੀ ਦੇਣ ਅਤੇ ਪੱਤਿਆਂ ਨੂੰ ਲੰਬੇ ਸਮੇਂ ਤੱਕ ਗਿੱਲਾ ਰੱਖਣ ਤੋਂ ਬਚੋ।",
            "ਬਿਮਾਰੀ ਦੇ ਢੁਕਵੇਂ ਪ੍ਰਬੰਧਨ ਲਈ ਸਥਾਨਕ ਖੇਤੀ ਮਾਹਿਰ ਦੀ ਸਲਾਹ ਲਵੋ।",
        ],
        "late": [
            "ਅਨੁਕੂਲ ਹਾਲਾਤਾਂ ਵਿੱਚ ਇਹ ਬਿਮਾਰੀ ਤੇਜ਼ੀ ਨਾਲ ਫੈਲ ਸਕਦੀ ਹੈ, ਇਸ ਲਈ ਨੇੜਲੇ ਬੂਟਿਆਂ ਦੀ ਵੀ ਜਾਂਚ ਕਰੋ।",
            "ਗਿੱਲੇ ਬੂਟਿਆਂ ਨੂੰ ਛੂਹਣ ਅਤੇ ਉੱਪਰੋਂ ਪਾਣੀ ਦੇਣ ਤੋਂ ਬਚੋ।",
            "ਬਿਮਾਰੀ ਦੀ ਪੁਸ਼ਟੀ ਅਤੇ ਢੁਕਵੇਂ ਇਲਾਜ ਲਈ ਸਥਾਨਕ ਖੇਤੀ ਮਾਹਿਰ ਦੀ ਜਲਦੀ ਸਲਾਹ ਲਵੋ।",
        ],
        "healthy": [
            "ਫਸਲ ਦੀ ਨਿਯਮਿਤ ਜਾਂਚ ਕਰਦੇ ਰਹੋ।",
            "ਸਹੀ ਸਿੰਚਾਈ, ਪੋਸ਼ਣ ਅਤੇ ਖੇਤ ਦੀ ਸਫ਼ਾਈ ਬਣਾਈ ਰੱਖੋ।",
            "ਇੱਕ ਤਸਵੀਰ ਨਾਲ ਹਰ ਬਿਮਾਰੀ ਨੂੰ ਰੱਦ ਨਹੀਂ ਕੀਤਾ ਜਾ ਸਕਦਾ, ਇਸ ਲਈ ਨਵੇਂ ਪੱਤਿਆਂ ਦੀ ਵੀ ਜਾਂਚ ਕਰੋ।",
        ],
    },
}


# ============================================================
# BUILD THE SIX MODEL CLASSES
#
# The public ADVICE structure remains:
# ADVICE[class_name][language] = {"title": ..., "items": [...]}
# ============================================================

_CLASS_DEFINITIONS = {
    "Potato_Early_Blight": ("potato", "early"),
    "Potato_Healthy": ("potato", "healthy"),
    "Potato_Late_Blight": ("potato", "late"),
    "Tomato_Early_Blight": ("tomato", "early"),
    "Tomato_Healthy": ("tomato", "healthy"),
    "Tomato_Late_Blight": ("tomato", "late"),
}


def _make_title(content, crop, condition):
    if condition == "healthy":
        return f"{content[crop]} — {content['healthy_title']}"

    title_key = "early_title" if condition == "early" else "late_title"
    return f"{content[crop]} — {content[title_key]}"


ADVICE = {}

for _class_name, (_crop, _condition) in _CLASS_DEFINITIONS.items():
    ADVICE[_class_name] = {}

    for _language, _content in LOCALIZED.items():
        ADVICE[_class_name][_language] = {
            "title": _make_title(_content, _crop, _condition),
            "items": list(_content[_condition]),
        }


# ============================================================
# TRANSLATION HELPER
#
# Recommendations are fully local.
# This helper preserves compatibility with main.py for UI/speech.
# Non-English arbitrary text is returned unchanged instead of
# making online requests or pretending it was translated.
# ============================================================

def translate_text(text, language="en"):
    """
    Return text unchanged if already prepared.

    Disease recommendations are translated locally through ADVICE.
    This function does not call an online translation service.
    For arbitrary UI/speech text, add localized strings separately.
    """
    if language not in LANGUAGE_CODES:
        return text

    if language == "en":
        return text

    return text


# ============================================================
# PUBLIC RECOMMENDATION FUNCTION
# ============================================================

def get_advice(class_name, language="en"):
    """
    Return a localized recommendation dictionary.

    Args:
        class_name: one of the six model class names.
        language: one of en, hi, te, ta, bn, gu, kn, ml, mr, pa.

    Returns:
        {
            "title": localized title,
            "items": [localized recommendation, ...]
        }
    """
    if language not in LANGUAGE_CODES:
        language = "en"

    if class_name not in ADVICE:
        return {
            "title": "Plant condition not recognized",
            "items": [
                "Capture a clear image of the affected leaf in good lighting.",
                "Consult a local agricultural expert if unusual symptoms appear.",
            ],
        }

    advice = ADVICE[class_name].get(language, ADVICE[class_name]["en"])

    # Return a copy so callers cannot accidentally modify stored advice.
    return {
        "title": advice["title"],
        "items": advice["items"].copy(),
    }
