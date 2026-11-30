"""Curated multilingual guidance; no automatic regional approval."""
from copy import deepcopy

RECORDS = {
    'Rice___Yellow_stem_borer': {'source_title': 'ICAR–NBAIR — Yellow stem borer in rice',
                                  'source_url': 'https://databases.nbair.res.in/rice/pest_description.php?user_id=1',
                                  'source_context': 'India',
                                  'source_checked': '2026-11-28',
                                  'actions': [{'id': 'inspect_rice_stems',
                                               'en': 'Check several plants for dried central shoots '
                                                     'during tillering and white panicles with '
                                                     'unfilled grains after heading. Note how much of '
                                                     'the field is affected.',
                                               'te': 'పిలకలు వచ్చే దశలో మధ్య చిగురు ఎండిపోయిందా '
                                                     'చూడండి. కంకులు వచ్చిన తర్వాత తెల్లగా మారి గింజలు '
                                                     'నిండని కంకులు ఉన్నాయా అని పలు మొక్కలను '
                                                     'పరిశీలించండి. పొలంలో ఎంత విస్తీర్ణం '
                                                     'ప్రభావితమైందో నమోదు చేయండి.',
                                               'hi': 'कल्ले निकलने की अवस्था में कई पौधों की बीच की '
                                                     'सूखी कोंपलें देखें। बालियाँ निकलने के बाद सफेद '
                                                     'बालियों में अधभरे या खाली दाने देखें। खेत में '
                                                     'प्रभावित हिस्से का फैलाव दर्ज करें।'},
                                              {'id': 'plan_stubble_management',
                                               'en': 'If yellow stem borer is confirmed, ask your '
                                                     'local agricultural extension worker about '
                                                     'coordinated tillage after harvest and whether '
                                                     'flooding afterward suits your field. These '
                                                     'measures can reduce larvae surviving in rice '
                                                     'stubble.',
                                               'te': 'వరి కాండం తొలిచే పురుగు నిర్ధారణైతే, కోత తర్వాత '
                                                     'సమన్వయంతో దున్నడం, ఆపై నీరు నిల్వ చేయడం మీ '
                                                     'పొలానికి అనుకూలమా అని స్థానిక వ్యవసాయ అధికారిని '
                                                     'అడగండి. ఈ చర్యలు వరి కొయ్యల్లో మిగిలే పురుగు '
                                                     'లార్వాలను తగ్గించగలవు.',
                                               'hi': 'पीले तना छेदक की पुष्टि होने पर स्थानीय कृषि '
                                                     'विस्तार कार्यकर्ता से कटाई के बाद मिलकर जुताई '
                                                     'करने और उसके बाद खेत में पानी भरने की उपयुक्तता '
                                                     'पूछें। इन उपायों से धान की ठूँठ में बचे लार्वा '
                                                     'कम हो सकते हैं।'}]},
    "Tomato___Late_blight": {
        "source_title": "TNAU Agritech — Tomato late blight",
        "source_url": "https://agritech.tnau.ac.in/crop_protection/tomato_diseases_8.html",
        "source_context": "Tamil Nadu, India",
        "actions": [
            {
                "id": "check_drainage",
                "en": "Check field drainage and address standing water where this can be done safely. TNAU lists proper drainage as a late-blight management practice.",
                "te": "పొలంలో నీటి పారుదలను పరిశీలించండి. సురక్షితంగా సాధ్యమైతే నిల్వ నీటిని తొలగించండి. సరైన నీటి పారుదల ఆలస్యపు ఎండు తెగులు నిర్వహణలో ఒక పద్ధతి అని టీఎన్‌ఏయూ పేర్కొంది.",
                "hi": "खेत में जल निकास जाँचें और जहाँ सुरक्षित हो वहाँ जमा पानी निकालें। टीएनएयू उचित जल निकास को पछेती झुलसा प्रबंधन का एक उपाय बताता है।",
            },
            {
                "id": "plan_rotation",
                "en": "For a future crop cycle, discuss a suitable crop-rotation plan with the local extension worker. Rotation is a preventive practice, not a cure for existing lesions.",
                "te": "తదుపరి పంట కాలానికి తగిన పంట మార్పిడి ప్రణాళికను స్థానిక వ్యవసాయ అధికారితో చర్చించండి. పంట మార్పిడి నివారణ పద్ధతి; ఇప్పటికే ఉన్న మచ్చలను నయం చేయదు.",
                "hi": "अगले फसल चक्र के लिए स्थानीय कृषि अधिकारी से उपयुक्त फसल चक्र योजना पर चर्चा करें। फसल चक्र एक रोकथाम उपाय है, मौजूदा धब्बों का इलाज नहीं।",
            },
        ],
    },
    "Apple___Apple_scab": {
        "source_title": "University of Minnesota Extension — Apple scab",
        "source_url": "https://extension.umn.edu/plant-diseases/apple-scab",
        "source_context": "Minnesota, United States",
        "actions": [
            {
                "id": "leaf_sanitation",
                "en": "If apple scab is confirmed, discuss seasonal cleanup of fallen leaves with the orchard adviser; the pathogen can survive in infected fallen leaves.",
                "te": "ఆపిల్ స్కాబ్ నిర్ధారితమైతే, రాలిన ఆకులను కాలానుగుణంగా తొలగించే విధానాన్ని తోట నిపుణుడితో చర్చించండి. తెగులు కారకం సోకిన రాలిన ఆకుల్లో జీవించగలదు.",
                "hi": "सेब की स्कैब की पुष्टि होने पर बागवानी सलाहकार से मौसम के अनुसार गिरे पत्तों की सफाई पर चर्चा करें। रोगजनक संक्रमित गिरे पत्तों में जीवित रह सकता है।",
            },
            {
                "id": "canopy_airflow",
                "en": "Discuss appropriate seasonal pruning and spacing to improve canopy airflow and leaf drying. Minnesota guidance needs local adaptation before orchard use.",
                "te": "చెట్ల మధ్య గాలి ప్రసరణ పెరిగి ఆకులు త్వరగా ఆరేలా తగిన కాలంలో కత్తిరింపు, మొక్కల మధ్య దూరం గురించి చర్చించండి. మిన్నెసోటా సూచనలను స్థానిక పరిస్థితులకు అనుగుణంగా మార్చాలి.",
                "hi": "पत्तों के जल्दी सूखने और पेड़ों में हवा के संचार के लिए उचित मौसम में छँटाई तथा दूरी पर चर्चा करें। मिनेसोटा की सलाह को स्थानीय परिस्थितियों के अनुसार अपनाना होगा।",
            },
        ],
    },
}

ADVISORY_LANGUAGES = ('en',
 'hi',
 'te',
 'bn',
 'gu',
 'kn',
 'ml',
 'mr',
 'pa',
 'ta',
 'as',
 'brx',
 'doi',
 'ks',
 'kok',
 'mai',
 'mni',
 'ne',
 'or',
 'sa',
 'sat',
 'sd',
 'ur')

PEST_GUIDANCE = {
    ("rice", 4, "ip102_004"): {"india": "Rice___Yellow_stem_borer"},
}

RICE_BORER_TRANSLATIONS = {'or': ('କୁଶି ବାହାରିବା ସମୟରେ କେତେକ ଧାନ ଗଛର ମଝି କୁଶି ଶୁଖିଛି କି ନାହିଁ ଦେଖନ୍ତୁ। ଶିଷ ବାହାରିବା ପରେ ଦାନା ନ ଭରିଥିବା ଧଳା ଶିଷ ଖୋଜନ୍ତୁ। କ୍ଷେତର କେତେ ଅଂଶ ପ୍ରଭାବିତ ହୋଇଛି, ଲେଖି ରଖନ୍ତୁ।', 'ହଳଦିଆ କାଣ୍ଡବିନ୍ଧା ପୋକ ଥିବା ନିଶ୍ଚିତ ହେଲେ, ଅମଳ ପରେ ମିଳିତ ଭାବେ ଜମି ଚାଷ କରିବା ଓ ତା’ପରେ କ୍ଷେତରେ ପାଣି ଭରିବା ଉପଯୁକ୍ତ କି ନାହିଁ, ସ୍ଥାନୀୟ କୃଷି ସମ୍ପ୍ରସାରଣ କର୍ମୀଙ୍କୁ ପଚାରନ୍ତୁ। ଏହା ଧାନ ଗଛର ଅବଶିଷ୍ଟ ଗୋଡ଼ାରେ ବଞ୍ଚିଥିବା ଲାର୍ଭା କମାଇପାରେ।'),
 'bn': ('কুশি বের হওয়ার পর্যায়ে কয়েকটি গাছের মাঝের কুশি শুকিয়েছে কি না দেখুন। শিষ বের হওয়ার পর দানা '
        'না-ভরা সাদা শিষ খুঁজুন। জমির কতটা অংশ আক্রান্ত, তা লিখে রাখুন।',
        'হলুদ মাজরা পোকা নিশ্চিত হলে, কাটার পর সমন্বয় করে জমি চাষ করা এবং পরে জমিতে পানি ভরানো উপযুক্ত কি '
        'না, তা স্থানীয় কৃষি সম্প্রসারণ কর্মীর কাছে জেনে নিন। এতে ধানের গোড়ায় বেঁচে থাকা লার্ভা কমতে '
        'পারে।'),
 'gu': ('ફૂટ આવવાની અવસ્થામાં કેટલાક છોડની વચ્ચેની કૂંપળ સુકાઈ છે કે નહીં તે જુઓ. ડૂંડા નીકળ્યા પછી દાણા '
        'ભરાયા ન હોય તેવા સફેદ ડૂંડા તપાસો. ખેતરનો કેટલો ભાગ અસરગ્રસ્ત છે તે નોંધો.',
        'પીળી થડછેદક જીવાતની પુષ્ટિ થાય તો કાપણી પછી સંકલિત ખેડ અને ત્યારબાદ ખેતરમાં પાણી ભરવાનું યોગ્ય છે '
        'કે નહીં તે સ્થાનિક કૃષિ વિસ્તરણ કર્મચારીને પૂછો. આ ઉપાયોથી ડાંગરની ઠૂંઠમાં બચેલી ઈયળો ઘટી શકે છે.'),
 'kn': ('ಮರಿ ಕಾಂಡಗಳು ಮೂಡುವ ಹಂತದಲ್ಲಿ ಹಲವು ಗಿಡಗಳ ಮಧ್ಯದ ಚಿಗುರು ಒಣಗಿದೆಯೇ ಎಂದು ನೋಡಿ. ತೆನೆ ಬಂದ ನಂತರ ಕಾಳು ತುಂಬದ '
        'ಬಿಳಿ ತೆನೆಗಳನ್ನು ಪರಿಶೀಲಿಸಿ. ಹೊಲದಲ್ಲಿ ಎಷ್ಟು ಭಾಗಕ್ಕೆ ಹಾನಿಯಾಗಿದೆ ಎಂದು ದಾಖಲಿಸಿ.',
        'ಹಳದಿ ಕಾಂಡ ಕೊರೆಯುವ ಹುಳು ದೃಢಪಟ್ಟರೆ, ಕೊಯ್ಲಿನ ನಂತರ ಸಮನ್ವಯದಿಂದ ಉಳುಮೆ ಮಾಡುವುದು ಮತ್ತು ಬಳಿಕ ಹೊಲದಲ್ಲಿ ನೀರು '
        'ನಿಲ್ಲಿಸುವುದು ಸೂಕ್ತವೇ ಎಂದು ಸ್ಥಳೀಯ ಕೃಷಿ ವಿಸ್ತರಣಾ ಕಾರ್ಯಕರ್ತರನ್ನು ಕೇಳಿ. ಇದರಿಂದ ಭತ್ತದ ಕೂಳೆಯಲ್ಲಿ ಉಳಿದ '
        'ಮರಿಹುಳುಗಳು ಕಡಿಮೆಯಾಗಬಹುದು.'),
 'ml': ('ചിനപ്പുകൾ വരുന്ന ഘട്ടത്തിൽ പല ചെടികളുടെയും നടുവിലെ തണ്ട് ഉണങ്ങിയിട്ടുണ്ടോ എന്നു നോക്കുക. കതിര് '
        'വന്നശേഷം മണി നിറയാത്ത വെളുത്ത കതിരുകൾ പരിശോധിക്കുക. പാടത്തിന്റെ എത്ര ഭാഗത്ത് ലക്ഷണങ്ങളുണ്ടെന്ന് '
        'രേഖപ്പെടുത്തുക.',
        'മഞ്ഞ തണ്ടുതുരപ്പൻ സ്ഥിരീകരിച്ചാൽ, വിളവെടുപ്പിനുശേഷം ഏകോപിച്ച് നിലം ഉഴുന്നതും തുടർന്ന് പാടത്ത് '
        'വെള്ളം കയറ്റുന്നതും അനുയോജ്യമാണോ എന്ന് പ്രാദേശിക കൃഷി ഉദ്യോഗസ്ഥനോട് ചോദിക്കുക. ഇത് നെൽക്കുറ്റിയിൽ '
        'ശേഷിക്കുന്ന പുഴുക്കളെ കുറയ്ക്കാൻ സഹായിക്കും.'),
 'mr': ('फुटवे येण्याच्या अवस्थेत काही रोपांचे मधले कोंब वाळले आहेत का ते पाहा. लोंब्या आल्यानंतर दाणे न '
        'भरलेल्या पांढऱ्या लोंब्या तपासा. शेताचा किती भाग बाधित आहे ते नोंदवा.',
        'पिवळ्या खोडकिडीची खात्री झाल्यास, कापणीनंतर समन्वयाने नांगरणी करणे आणि त्यानंतर शेतात पाणी भरणे '
        'योग्य आहे का, हे स्थानिक कृषी विस्तार कर्मचाऱ्याला विचारा. यामुळे भाताच्या खुंटात उरलेल्या अळ्या '
        'कमी होऊ शकतात.'),
 'pa': ('ਫੁਟਾਰੇ ਪੈਣ ਵੇਲੇ ਕਈ ਬੂਟਿਆਂ ਦੇ ਵਿਚਕਾਰਲੇ ਸੁੱਕੇ ਫੁਟਾਰੇ ਵੇਖੋ। ਸਿੱਟੇ ਨਿਕਲਣ ਤੋਂ ਬਾਅਦ ਦਾਣਿਆਂ ਤੋਂ ਖਾਲੀ ਚਿੱਟੇ '
        'ਸਿੱਟੇ ਵੇਖੋ। ਖੇਤ ਦਾ ਕਿੰਨਾ ਹਿੱਸਾ ਪ੍ਰਭਾਵਿਤ ਹੈ, ਇਹ ਦਰਜ ਕਰੋ।',
        'ਪੀਲੇ ਤਣਾ ਛੇਦਕ ਦੀ ਪੁਸ਼ਟੀ ਹੋਵੇ ਤਾਂ ਸਥਾਨਕ ਖੇਤੀਬਾੜੀ ਵਿਸਥਾਰ ਕਰਮਚਾਰੀ ਨੂੰ ਪੁੱਛੋ ਕਿ ਵਾਢੀ ਤੋਂ ਬਾਅਦ ਤਾਲਮੇਲ '
        'ਨਾਲ ਵਾਹੁਣਾ ਅਤੇ ਫਿਰ ਖੇਤ ਵਿੱਚ ਪਾਣੀ ਭਰਨਾ ਢੁਕਵਾਂ ਹੈ ਜਾਂ ਨਹੀਂ। ਇਸ ਨਾਲ ਝੋਨੇ ਦੇ ਮੁੱਢਾਂ ਵਿੱਚ ਬਚੀਆਂ ਸੁੰਡੀਆਂ '
        'ਘਟ ਸਕਦੀਆਂ ਹਨ।'),
 'ta': ('தூர் கட்டும் பருவத்தில் பல செடிகளின் நடுக்குருத்து காய்ந்துள்ளதா என்று பாருங்கள். கதிர் வெளிவந்த '
        'பிறகு மணிகள் நிரம்பாத வெண்கதிர்களைத் தேடுங்கள். வயலில் பாதிப்பு எவ்வளவு பரவியுள்ளது என்று பதிவு '
        'செய்யுங்கள்.',
        'மஞ்சள் தண்டுத் துளைப்பான் உறுதியானால், அறுவடைக்குப் பிறகு ஒருங்கிணைந்து உழுவதும் பின்னர் வயலில் '
        'நீர் தேக்குவதும் பொருத்தமா என உள்ளூர் வேளாண் விரிவாக்கப் பணியாளரிடம் கேளுங்கள். இது நெல் '
        'அடித்தண்டில் எஞ்சிய புழுக்களைக் குறைக்க உதவும்.')}
for language, texts in RICE_BORER_TRANSLATIONS.items():
    for action, translated in zip(RECORDS["Rice___Yellow_stem_borer"]["actions"], texts, strict=True):
        action[language] = translated


def build_guidance(class_name, region):
    record = RECORDS.get(class_name)
    return {
        "status": "reference_based_options" if record else "no_curated_actions",
        "class_name": class_name,
        "requested_region": region,
        "condition_confirmed": False,
        "regional_applicability_verified": False,
        "translation_review": "human_language_review_pending",
        "severity": None,
        "severity_status": "not_assessed",
        "source_checked": "2026-11-17",
        "available_languages": [
            language for language in ADVISORY_LANGUAGES
            if record and record["actions"]
            and all(action.get(language) for action in record["actions"])
        ],
        "record": deepcopy(record),
        "provenance": "curated_source_paraphrase_not_llama_generated",
    }


def build_pest_guidance(detections, crop, region):
    crop_key = crop.strip().casefold()
    if crop_key == "paddy":
        crop_key = "rice"
    identities = {(item.get("class_id"), item.get("label")) for item in detections}
    references = {}
    if len(identities) == 1:
        class_id, label = next(iter(identities))
        references = PEST_GUIDANCE.get((crop_key, class_id, label), {})

    region_key = region.strip().casefold()
    source_region = region_key if region_key in references else "india"
    guidance = build_guidance(references.get(source_region), region)
    if guidance["record"]:
        guidance["source_checked"] = guidance["record"]["source_checked"]
        guidance["source_scope"] = "national" if source_region == "india" else "state"
    else:
        guidance["status"] = "no_verified_pest_identity"
    return guidance

RECORDS["Tomato___Early_blight"] = {'source_title': 'University of Minnesota Extension — Early blight in tomato '
                 'and potato',
 'source_url': 'https://extension.umn.edu/agriculture/specialty-crops/vegetable-farming/disease-management/early-blight-in-tomato-and-potato',
 'source_context': 'Minnesota, United States',
 'actions': [{'id': 'early_blight_manage_leaves',
              'en': 'Check older, lower leaves for brown spots with rings. If '
                    'early blight is confirmed, remove affected lower leaves '
                    'when dry, clean tools, and take the debris away from the '
                    'crop.',
              'te': 'కింది పాత ఆకులపై వలయాల్లా కనిపించే గోధుమ మచ్చలు ఉన్నాయో '
                    'చూడండి. తెగులు నిర్ధారణైతే, ఆకులు పొడిగా ఉన్నప్పుడు '
                    'దెబ్బతిన్న కింది ఆకులను తీసేయండి. పనిముట్లను శుభ్రం చేసి, '
                    'తీసిన ఆకులను పంటకు దూరంగా పెట్టండి.',
              'hi': 'नीचे की पुरानी पत्तियों पर गोल छल्लों वाले भूरे धब्बे '
                    'देखें। रोग की पुष्टि होने पर सूखी अवस्था में प्रभावित '
                    'निचली पत्तियाँ हटाएँ, औज़ार साफ करें और पत्तियाँ फसल से '
                    'दूर ले जाएँ।'},
             {'id': 'early_blight_reduce_leaf_wetness',
              'en': 'Water at the base and mulch bare soil to reduce '
                    'splashing. If new spots keep appearing, show clear photos '
                    'of several plants to your local agriculture officer.',
              'te': 'మొక్క మొదట్లో నీరు పోయండి. మట్టి ఆకులపై ఎగరకుండా నేలను '
                    'గడ్డితో కప్పండి. కొత్త మచ్చలు వస్తూనే ఉంటే, కొన్ని మొక్కల '
                    'స్పష్టమైన ఫోటోలను స్థానిక వ్యవసాయ అధికారికి చూపించండి.',
              'hi': 'पौधों की जड़ के पास पानी दें और मिट्टी पर मल्च बिछाएँ '
                    'ताकि छींटे कम पड़ें। नए धब्बे आते रहें तो कई पौधों की साफ '
                    'तस्वीरें स्थानीय कृषि अधिकारी को दिखाएँ।'}]}

# Field actions for the existing verified advisory records.
for _label, _changes in {'Tomato___Late_blight': {'check_drainage': {'en': 'Today, check leaf '
                                                   'undersides and stems for '
                                                   'wet-looking dark patches. '
                                                   'Clear blocked drains and '
                                                   'remove standing water '
                                                   'where safe.',
                                             'te': 'ఈరోజే ఆకుల అడుగుభాగం, '
                                                   'కాండాలపై నీటితో తడిసినట్టు '
                                                   'కనిపించే నల్ల మచ్చలు '
                                                   'ఉన్నాయో చూడండి. నీటి '
                                                   'కాలువల్లో అడ్డంకులు '
                                                   'తొలగించి, సురక్షితంగా '
                                                   'సాధ్యమైతే నిల్వ నీటిని '
                                                   'బయటకు పంపండి.'},
                          'plan_rotation': {'en': 'If dark patches are '
                                                  'spreading quickly, show '
                                                  'leaf and stem photos to '
                                                  'your local agriculture '
                                                  'officer today. Discuss crop '
                                                  'rotation for the next '
                                                  'season.',
                                            'te': 'నల్ల మచ్చలు వేగంగా '
                                                  'వ్యాపిస్తే, ఆకులు మరియు '
                                                  'కాండాల ఫోటోలను ఈరోజే '
                                                  'స్థానిక వ్యవసాయ అధికారికి '
                                                  'చూపించండి. వచ్చే '
                                                  'సీజన్\u200cలో పంట మార్పిడి '
                                                  'గురించి కూడా అడగండి.'}},
 'Rice___Yellow_stem_borer': {'inspect_rice_stems': {'en': 'Check several rice '
                                                           'clumps for dried '
                                                           'central shoots or '
                                                           'white, empty '
                                                           'panicles. Count '
                                                           'the affected '
                                                           'clumps and remove '
                                                           'visible egg masses '
                                                           'where practical '
                                                           'once the pest is '
                                                           'confirmed.',
                                                     'or': 'ଧାନର କେତୋଟି ବୁଦା '
                                                           'ଯାଞ୍ଚ କରନ୍ତୁ। ମଝି '
                                                           'କଅଁଳ ଶୁଖିଯାଇଛି '
                                                           'କିମ୍ବା ଧଳା ଶିଷରେ '
                                                           'ଦାନା ନାହିଁ କି '
                                                           'ଦେଖନ୍ତୁ। ପ୍ରଭାବିତ '
                                                           'ବୁଦା ଗଣନ୍ତୁ। ପୋକ '
                                                           'ଚିହ୍ନଟ ହେଲେ, ସମ୍ଭବ '
                                                           'ହେଲେ ଦେଖାଯାଉଥିବା '
                                                           'ଅଣ୍ଡା ଗୋଛା '
                                                           'ହଟାନ୍ତୁ।'},
                              'plan_stubble_management': {'en': 'If damage is '
                                                                'increasing, '
                                                                'share the '
                                                                'counts and '
                                                                'crop stage '
                                                                'with the '
                                                                'agriculture '
                                                                'officer. '
                                                                'After '
                                                                'harvest, ask '
                                                                'about '
                                                                'coordinated '
                                                                'tillage and '
                                                                'locally '
                                                                'suitable '
                                                                'stubble '
                                                                'management.',
                                                          'or': 'କ୍ଷତି '
                                                                'ବଢ଼ୁଥିଲେ, '
                                                                'ପ୍ରଭାବିତ '
                                                                'ବୁଦାର ସଂଖ୍ୟା '
                                                                'ଓ ଧାନର ବୃଦ୍ଧି '
                                                                'ଅବସ୍ଥା କୃଷି '
                                                                'ଅଧିକାରୀଙ୍କୁ '
                                                                'ଜଣାନ୍ତୁ। ଅମଳ '
                                                                'ପରେ ମିଳିତ '
                                                                'ଭାବେ ଜମି ଚାଷ '
                                                                'କରିବା ଓ ଧାନ '
                                                                'ମୂଳର ପରିଚାଳନା '
                                                                'ବିଷୟରେ '
                                                                'ପଚାରନ୍ତୁ।'}}}.items():
    for _action in RECORDS[_label]["actions"]:
        _action.update(_changes.get(_action["id"], {}))

RECORDS["Rice___Yellow_stem_borer"]["additional_source_url"] = (
    "https://icar-crri.in/wp-content/uploads/2024/03/AAS_March_2024_I_English.pdf"
)


# AGRIVISION_TRANSLATION_DRAFTS_V1
def _add_local_translation_drafts(records):
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "models/advice_translation_drafts_v1.json"
    if not path.is_file():
        return
    drafts = json.loads(path.read_text(encoding="utf-8"))
    for label, record in records.items():
        for action in record["actions"]:
            row = drafts.get(label, {}).get(action["id"], {})
            if row.get("english") != action["en"].strip():
                continue
            added = []
            for language, text in row["text"].items():
                if isinstance(text, str) and text.strip() and not (action.get(language) or "").strip():
                    action[language] = text
                    added.append(language)
            if added:
                action["draft_languages"] = added

_add_local_translation_drafts(RECORDS)


# Additional sourced disease management plans.
for _condition, _plan in {'Corn___Cercospora_leaf_spot Gray_leaf_spot': {'actions': [{'en': 'For the next season, plan a rotation out of maize. '
                                                                   'The fungus can survive in maize residue, so '
                                                                   'discuss residue management suited to your soil and '
                                                                   'field.',
                                                             'hi': 'अगले मौसम में मक्के की जगह दूसरी फसल की योजना '
                                                                   'बनाएँ। कवक मक्के के अवशेषों में रह सकता है। अपनी '
                                                                   'मिट्टी और खेत के अनुसार अवशेष प्रबंधन पर सलाह लें।',
                                                             'id': 'maize_gray_spot_rotate',
                                                             'te': 'తదుపరి సీజన్\u200cలో మొక్కజొన్నకు బదులుగా వేరే '
                                                                   'పంటను వేయడానికి ప్రణాళిక చేయండి. శిలీంధ్రం '
                                                                   'మొక్కజొన్న అవశేషాల్లో నిలిచి ఉండవచ్చు. మీ నేలకు '
                                                                   'సరిపోయే అవశేషాల నిర్వహణ గురించి చర్చించండి.'},
                                                            {'en': 'Ask your local seed supplier or agricultural '
                                                                   'adviser about maize hybrids with gray leaf spot '
                                                                   'resistance that suit your area.',
                                                             'hi': 'अपने क्षेत्र के लिए उपयुक्त धूसर पत्ती धब्बा '
                                                                   'प्रतिरोधी मक्का संकरों के बारे में स्थानीय बीज '
                                                                   'विक्रेता या कृषि सलाहकार से पूछें।',
                                                             'id': 'maize_gray_spot_variety',
                                                             'te': 'మీ ప్రాంతానికి సరిపోయే బూడిద ఆకు మచ్చ నిరోధక '
                                                                   'మొక్కజొన్న సంకర రకాల గురించి స్థానిక విత్తన '
                                                                   'విక్రేతను లేదా వ్యవసాయ అధికారిని అడగండి.'}],
                                                'source_context': 'Minnesota, United States',
                                                'source_title': 'University of Minnesota Extension — Gray leaf spot on '
                                                                'corn',
                                                'source_url': 'https://extension.umn.edu/agriculture/crop-production/corn/gray-leaf-spot-on-corn'},
 'Grape___Black_rot': {'actions': [{'en': 'Before new growth starts, remove shriveled affected berries and diseased '
                                          'prunings from the vines and vineyard floor. Ask how to dispose of them '
                                          'locally.',
                                    'hi': 'नई वृद्धि शुरू होने से पहले बेलों और बाग की जमीन से सिकुड़े संक्रमित फल और '
                                          'रोगग्रस्त कटी टहनियाँ हटाएँ। स्थानीय स्तर पर उनके निपटान का तरीका पूछें।',
                                    'id': 'grape_black_rot_remove_mummies',
                                    'te': 'కొత్త పెరుగుదల మొదలయ్యే ముందు తీగలపై, తోట నేలపై ఉన్న ముడుచుకున్న తెగులు '
                                          'సోకిన పండ్లు, కత్తిరించిన సోకిన కొమ్మలను తొలగించండి. వాటిని స్థానికంగా ఎలా '
                                          'పారవేయాలో తెలుసుకోండి.'},
                                   {'en': 'If this plot has had black rot before, plan early-season prevention with '
                                          'your local adviser. Ask about less susceptible varieties when replacing '
                                          'vines.',
                                    'hi': 'यदि इस बाग में पहले काला सड़न रोग हुआ हो, तो स्थानीय सलाहकार के साथ मौसम की '
                                          'शुरुआत में रोकथाम की योजना बनाएँ। बेलें बदलते समय कम संवेदनशील किस्मों के '
                                          'बारे में पूछें।',
                                    'id': 'grape_black_rot_prevent',
                                    'te': 'ఈ తోటలో గతంలో నల్ల కుళ్లు ఉంటే, సీజన్ ప్రారంభంలోనే నివారణ ప్రణాళికను '
                                          'స్థానిక వ్యవసాయ అధికారితో రూపొందించండి. తీగలను మార్చేటప్పుడు తక్కువగా సోకే '
                                          'రకాల గురించి అడగండి.'}],
                       'source_context': 'Pennsylvania, United States',
                       'source_title': 'Penn State Extension — Grape black rot',
                       'source_url': 'https://extension.psu.edu/grape-disease-black-rot'},
 'Potato___Early_blight': {'actions': [{'en': 'Check the irrigation schedule and avoid giving more water than the crop '
                                              'needs. Avoid injuring the tubers during field work.',
                                        'hi': 'सिंचाई का समय देखें और फसल की जरूरत से ज्यादा पानी देने से बचें। खेत '
                                              'में काम करते समय कंदों को चोट से बचाएँ।',
                                        'id': 'potato_early_check_irrigation',
                                        'te': 'నీరు పెట్టే సమయాలను పరిశీలించి, పంటకు అవసరమైన దానికంటే ఎక్కువ నీరు '
                                              'ఇవ్వకండి. పొలంలో పని చేసేటప్పుడు దుంపలకు గాయాలు కాకుండా చూసుకోండి.'},
                                       {'en': 'After harvest, remove affected crop debris and rotate to a crop outside '
                                              'the potato family. Check the choice with your local agricultural '
                                              'adviser.',
                                        'hi': 'कटाई के बाद प्रभावित फसल के अवशेष हटाएँ और अगली बार आलू के परिवार से '
                                              'अलग फसल लगाएँ। फसल का चुनाव स्थानीय कृषि सलाहकार से करें।',
                                        'id': 'potato_early_rotation',
                                        'te': 'కోత తర్వాత తెగులు సోకిన పంట అవశేషాలను తొలగించి, బంగాళాదుంప కుటుంబానికి '
                                              'చెందని పంటతో మార్పిడి చేయండి. పంట ఎంపికను స్థానిక వ్యవసాయ అధికారితో '
                                              'చర్చించండి.'}],
                           'source_context': 'Minnesota, United States',
                           'source_title': 'University of Minnesota Extension — Early blight in potato',
                           'source_url': 'https://smfarm.cfans.umn.edu/pests-and-diseases/pests-crop-specific-information/potatoes'},
 'Squash___Powdery_mildew': {'actions': [{'en': 'Scout older leaves regularly and track whether new plants develop '
                                                'patches. If the affected area grows, share the counts with your local '
                                                'agricultural adviser.',
                                          'hi': 'पुरानी पत्तियाँ नियमित रूप से देखें और लिखें कि नए पौधों पर धब्बे आ '
                                                'रहे हैं या नहीं। प्रभावित क्षेत्र बढ़े तो पौधों की गिनती स्थानीय कृषि '
                                                'सलाहकार को बताएँ।',
                                          'id': 'squash_powdery_monitor',
                                          'te': 'పాత ఆకులను క్రమం తప్పకుండా పరిశీలించి, ఇతర మొక్కల్లో కొత్త మచ్చలు '
                                                'వస్తున్నాయో నమోదు చేయండి. ప్రభావిత ప్రాంతం పెరిగితే మొక్కల లెక్కను '
                                                'స్థానిక వ్యవసాయ అధికారికి తెలియజేయండి.'},
                                         {'en': 'For the next planting, choose a locally suitable resistant variety '
                                                'and leave the recommended spacing between plants to improve air '
                                                'movement.',
                                          'hi': 'अगली बुवाई के लिए स्थानीय परिस्थितियों के अनुकूल प्रतिरोधी किस्म '
                                                'चुनें। हवा के आवागमन के लिए पौधों के बीच सुझाई गई दूरी रखें।',
                                          'id': 'squash_powdery_prevent',
                                          'te': 'తదుపరి నాటుకు స్థానికంగా సరిపోయే నిరోధక రకాన్ని ఎంచుకోండి. గాలి ఆడేలా '
                                                'మొక్కల మధ్య సూచించిన దూరం ఉంచండి.'}],
                             'source_context': 'Minnesota, United States',
                             'source_title': 'University of Minnesota Extension — Powdery mildew of cucurbits',
                             'source_url': 'https://extension.umn.edu/agriculture/specialty-crops/vegetable-farming/disease-management/powdery-mildew-of-cucurbits'}}.items():
    RECORDS.setdefault(_condition, _plan)
