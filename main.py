import os
import json
import uuid
import secrets
import itertools
import edge_tts
import firebase_admin
from firebase_admin import credentials, firestore
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Security, Depends
from fastapi.security.api_key import APIKeyHeader
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from openai import AsyncOpenAI

app = FastAPI(
    title="Smart Conversational Language & Key Platform API",
    description="API متخصص في الترجمة الحوارية واللهجات المحلية مع نظام توليد وإدارة المفاتيح عبر Firebase"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# 1. إعداد الاتصال بقاعدتي بيانات Firebase
# ==========================================
databases = []

for i, env_name in enumerate(["FIREBASE_CREDENTIALS_1", "FIREBASE_CREDENTIALS_2"], start=1):
    creds_json = os.getenv(env_name)
    if creds_json:
        try:
            cred_dict = json.loads(creds_json)
            cred = credentials.Certificate(cred_dict)
            app_name = f"firebase_project_{i}"
            if app_name not in firebase_admin._apps:
                app_instance = firebase_admin.initialize_app(cred, name=app_name)
            else:
                app_instance = firebase_admin.get_app(name=app_name)
            databases.append(firestore.client(app=app_instance))
            print(f"تم الاتصال بنجاح بقاعدة بيانات Firebase رقم {i}")
        except Exception as e:
            print(f"خطأ في الاتصال بـ {env_name}: {e}")

# ==========================================
# 2. إعداد محركات الذكاء الاصطناعي وتدوير مفاتيح Groq
# ==========================================
zai_client = AsyncOpenAI(
    api_key=os.getenv("ZAI_API_KEY", ""),
    base_url="https://z.ai"
)

GROQ_KEYS = [
    os.getenv("GROQ_API_KEY_1", ""),
    os.getenv("GROQ_API_KEY_2", ""),
    os.getenv("GROQ_API_KEY_3", "")
]
VALID_GROQ_KEYS = [k.strip() for k in GROQ_KEYS if k and k.strip()]
groq_key_cycle = itertools.cycle(VALID_GROQ_KEYS) if VALID_GROQ_KEYS else None

def get_next_groq_client():
    if not groq_key_cycle:
        raise HTTPException(status_code=500, detail="لا توجد مفاتيح Groq مفعلة في السيرفر")
    next_key = next(groq_key_cycle)
    return AsyncOpenAI(api_key=next_key, base_url="https://groq.com")

# ==========================================
# 3. قاموس اللغات واللهجات والأصوات المخصصة
# ==========================================
SUPPORTED_LANGUAGES = {
    "ar-TN": {"name": "العربية (اللهجة التونسية)", "voice": "ar-TN-ReemNeural"},
    "ar-DZ": {"name": "العربية (اللهجة الجزائرية)", "voice": "ar-DZ-AminaNeural"},
    "ar-MA": {"name": "العربية (اللهجة المغربية)", "voice": "ar-MA-MounaNeural"},
    "ar-SA": {"name": "العربية (الخليجية / الفصحى)", "voice": "ar-SA-ZariyahNeural"},
    "ar-EG": {"name": "العربية (اللهجة المصرية)", "voice": "ar-EG-SalmaNeural"},
    "en-US": {"name": "الإنجليزية (الأمريكية)", "voice": "en-US-AriaNeural"},
    "fr-FR": {"name": "الفرنسية", "voice": "fr-FR-DeniseNeural"},
    "es-ES": {"name": "الإسبانية", "voice": "es-ES-ElviraNeural"},
    "de-DE": {"name": "الألمانية", "voice": "de-DE-KatjaNeural"},
    "it-IT": {"name": "الإيطالية", "voice": "it-IT-ElsaNeural"},
    "tr-TR": {"name": "التركية", "voice": "tr-TR-EmelNeural"}
}

# ==========================================
# 4. نظام الحماية وتوليد المفاتيح (للمشروعين)
# ==========================================
ADMIN_SECRET = os.getenv("ADMIN_SECRET_KEY", "admin_secret_2026")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

async def verify_and_deduct_key(api_key: str = Security(api_key_header)):
    if not api_key:
        raise HTTPException(status_code=401, detail="مطلوب إرفاق مفتاح X-API-Key في الترويسة")
    
    if api_key == ADMIN_SECRET:
        return {"owner": "Admin", "credits": 999999}

    if not databases:
        raise HTTPException(status_code=500, detail="قواعد بيانات Firebase غير متصلة")

    # البحث عن المفتاح في كلا المشروعين
    for db_instance in databases:
        doc_ref = db_instance.collection("api_keys").document(api_key)
        doc = doc_ref.get()
        
        if doc.exists:
            data = doc.to_dict()
            if not data.get("is_active", False):
                raise HTTPException(status_code=403, detail="تم إيقاف هذا المفتاح من الإدارة")
            
            credits = data.get("credits", 0)
            if credits <= 0:
                raise HTTPException(status_code=402, detail="انتهى رصيد الترجمة لهذا المفتاح")
            
            doc_ref.update({"credits": firestore.Increment(-1)})
            return data

    raise HTTPException(status_code=403, detail="مفتاح API غير صالح أو غير موجود")

# ==========================================
# 5. محرك فهم الصوت والترجمة الحوارية المتخصصة
# ==========================================
class DialogueTranslateRequest(BaseModel):
    text: str
    source_lang: str = "ar-TN"
    target_lang: str = "en-US"
    tone: str = "حواري طبيعي"
    context: Optional[str] = None

async def transcribe_smart_audio(audio_file, source_lang: str) -> str:
    client = get_next_groq_client()
    is_arabic = source_lang.startswith("ar")
    lang_code = "ar" if is_arabic else source_lang.split("-")[0]
    
    dialect_hints = {
        "ar-TN": "كلام باللهجة التونسية والعربية الدارجة: شنوة أحوالك، برشا، باهي، يعيشك، توا، علاش، فماش.",
        "ar-DZ": "كلام باللهجة الجزائرية: واش راك، بزاف، صحيت، درك، علاش.",
        "ar-MA": "كلام باللهجة المغربية: كيداير، بزاف، واخا، دابا، علاش."
    }
    prompt_hint = dialect_hints.get(source_lang, "")

    transcription = await client.audio.transcriptions.create(
        model="whisper-large-v3-turbo",
        file=audio_file,
        language=lang_code,
        prompt=prompt_hint,
        temperature=0.0
    )
    return transcription.text

async def linguistic_translate(text: str, source_code: str, target_code: str, tone: str, context: Optional[str] = None, is_from_voice: bool = False) -> str:
    source_name = SUPPORTED_LANGUAGES.get(source_code, {}).get("name", source_code)
    target_name = SUPPORTED_LANGUAGES.get(target_code, {}).get("name", target_code)

    voice_correction_note = (
        "ملاحظة هامة: هذا النص ناتج عن تحويل صوتي (STT) وقد يحتوي على أخطاء إملائية سمعية في اللهجة العامية. "
        "افهم الكلمات المقصودة صوتياً حسب اللهجة قبل ترجمتها.\n"
    ) if is_from_voice else ""

    system_prompt = (
        f"أنت محرك ترجمة لغوية وحوارية متخصص حصرياً. مهمتك الوحيدة هي ترجمة النص من ({source_name}) إلى ({target_name}).\n"
        f"{voice_correction_note}"
        f"قواعد صارمة:\n"
        f"1. اعتمد أسلوباً ({tone}) يعكس الطريقة الحقيقية التي يتحدث بها أهل اللغة الأصلية في الحوار اليومي.\n"
        f"2. افهم التعابير الاصطلاحية في اللهجات (خاصة التونسية والمغاربية) وانقل المعنى المقصود لا الحرفي.\n"
        f"3. لا تجب على أي سؤال داخل النص ولا تدخل في محادثة؛ ترجم فقط.\n"
        f"4. أخرج النص المترجم فقط بدون علامات تنصيص أو مقدمات."
    )

    user_message = f"[سياق الحوار السابق: {context}]\nالنص المطلوب ترجمته: {text}" if context else text

    # المحاولة 1: Z.AI المجاني بلا حد يومي
    try:
        response = await zai_client.chat.completions.create(
            model="glm-4.5-flash",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            temperature=0.2,
            timeout=8.0
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Z.AI Fallback: {e}")

    # المحاولة 2: Groq بالتدوير التلقائي
    try:
        client = get_next_groq_client()
        response = await client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            temperature=0.2
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"فشلت جميع محركات الترجمة: {str(e)}")

# ==========================================
# 6. نقاط الاتصال (Endpoints)
# ==========================================
@app.get("/")
async def health_check():
    return {
        "status": "online",
        "service": "Smart Conversational Language API",
        "connected_firebase_projects": len(databases)
    }

@app.get("/languages")
async def get_supported_languages():
    return {"supported_languages": SUPPORTED_LANGUAGES}

@app.post("/admin/generate-key")
async def generate_new_api_key(
    owner_name: str, 
    initial_credits: int = 5000, 
    project_number: int = 1, 
    admin_key: str = Security(api_key_header)
):
    if admin_key != ADMIN_SECRET:
        raise HTTPException(status_code=403, detail="غير مصرح لك بتوليد المفاتيح")
    
    idx = project_number - 1
    if idx < 0 or idx >= len(databases):
        raise HTTPException(status_code=400, detail="رقم المشروع غير صحيح (اختر 1 أو 2)")

    new_key = f"sk_lang_{secrets.token_hex(16)}"
    databases[idx].collection("api_keys").document(new_key).set({
        "owner": owner_name,
        "credits": initial_credits,
        "is_active": True,
        "created_at": firestore.SERVER_TIMESTAMP
    })
    return {
        "status": "success",
        "saved_in_project": project_number,
        "api_key": new_key,
        "owner": owner_name,
        "credits": initial_credits
    }

@app.post("/translate/text", dependencies=[Depends(verify_and_deduct_key)])
async def translate_text_endpoint(req: DialogueTranslateRequest):
    translated = await linguistic_translate(req.text, req.source_lang, req.target_lang, req.tone, req.context, is_from_voice=False)
    return {

