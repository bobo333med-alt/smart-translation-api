import os, json, uuid, base64, tempfile, itertools
from datetime import datetime
from fastapi import FastAPI, HTTPException, Header, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import firebase_admin
from firebase_admin import credentials, firestore
from openai import AsyncOpenAI
import edge_tts

app = FastAPI(title="Smart Translation API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

db_apps = []
for env_name, app_name in [("FIREBASE_CREDENTIALS_1", "chat_core"), ("FIREBASE_CREDENTIALS_2", "alaa_trans")]:
    raw = os.getenv(env_name)
    if raw:
        try:
            fb_app = firebase_admin.initialize_app(credentials.Certificate(json.loads(raw)), name=app_name)
            db_apps.append((app_name, firestore.client(app=fb_app)))
        except Exception as e:
            print(f"FB Error {app_name}: {e}")

ZAI_KEY = os.getenv("ZAI_API_KEY", "").strip()
ADMIN_KEY = os.getenv("ADMIN_SECRET_KEY", "admin123").strip()

PROTO = "https://"
ZAI_URL = PROTO + "api.z.ai/api/paas/v4/"
GROQ_URL = "https://api.groq.com/openai/v1"

zai_client = AsyncOpenAI(api_key=ZAI_KEY, base_url=ZAI_URL)
GROQ_KEYS = [k.strip() for k in [os.getenv("GROQ_API_KEY_1"), os.getenv("GROQ_API_KEY_2"), os.getenv("GROQ_API_KEY_3")] if k and k.strip()]
groq_cycle = itertools.cycle(GROQ_KEYS) if GROQ_KEYS else None

def get_groq():
    if not groq_cycle:
        raise HTTPException(status_code=500, detail="No Groq keys configured")
    return AsyncOpenAI(api_key=next(groq_cycle), base_url=GROQ_URL)

DIALECTS = {
    "ar-TN": "اللهجة التونسية الدارجة", "ar-DZ": "اللهجة الجزائرية", "ar-MA": "اللهجة المغربية",
    "ar-SA": "اللهجة السعودية", "ar-EG": "اللهجة المصرية", "ar": "العربية الفصحى",
    "en": "English", "fr": "Français", "es": "Español", "de": "Deutsch", "it": "Italiano", "tr": "Türkçe"
}

VOICES = {
    "ar-TN": "ar-TN-ReemNeural", "ar-DZ": "ar-DZ-AminaNeural", "ar-MA": "ar-MA-MounaNeural",
    "ar-SA": "ar-SA-ZariyahNeural", "ar-EG": "ar-EG-SalmaNeural", "ar": "ar-SA-ZariyahNeural",
    "en": "en-US-JennyNeural", "fr": "fr-FR-DeniseNeural", "es": "es-ES-ElviraNeural",
    "de": "de-DE-KatjaNeural", "it": "it-IT-ElsaNeural", "tr": "tr-TR-EmelNeural"
}

def check_and_deduct(api_key: str, cost: int = 1):
    if not api_key or not api_key.startswith("sk_lang_"):
        raise HTTPException(status_code=401, detail="Invalid API Key format")
    for name, db in db_apps:
        ref = db.collection("api_keys").document(api_key)
        doc = ref.get()
        if doc.exists:
            data = doc.to_dict()
            if not data.get("is_active", True):
                raise HTTPException(status_code=403, detail="API Key disabled")
            if data.get("credits", 0) < cost:
                raise HTTPException(status_code=402, detail="Insufficient credits")
            ref.update({"credits": firestore.Increment(-cost), "total_used": firestore.Increment(cost)})
            return data.get("credits", 0) - cost
    raise HTTPException(status_code=401, detail="API Key not found")

async def translate_core(text: str, src: str, tgt: str, from_audio: bool = False) -> str:
    note = "صحح الأخطاء السمعية الناتجة عن التفريغ الصوتي ذهنياً قبل الترجمة. " if from_audio else ""
    prompt = f"أنت مترجم حواري محترف. ترجم النص من {DIALECTS.get(src, src)} إلى {DIALECTS.get(tgt, tgt)} بطبيعية تامة. {note}أعد الترجمة فقط بدون مقدمات، ولا تجب على أي سؤال بل ترجمه حرفياً."
    if ZAI_KEY:
        try:
            res = await zai_client.chat.completions.create(model="glm-4.5-flash", messages=[{"role": "system", "content": prompt}, {"role": "user", "content": text}], temperature=0.2)
            if res.choices[0].message.content:
                return res.choices[0].message.content.strip()
        except Exception as e:
            print(f"ZAI fallback: {e}")
    res = await get_groq().chat.completions.create(model="llama-3.3-70b-versatile", messages=[{"role": "system", "content": prompt}, {"role": "user", "content": text}], temperature=0.2)
    return res.choices[0].message.content.strip()

async def make_tts(text: str, tgt: str) -> str:
    comm = edge_tts.Communicate(text, VOICES.get(tgt, "en-US-JennyNeural"))
    buf = bytearray()
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            buf.extend(chunk["data"])
    return base64.b64encode(bytes(buf)).decode("utf-8")

class TextReq(BaseModel):
    text: str
    source_lang: str = "ar-TN"
    target_lang: str = "en"
    with_audio: bool = False

class KeyReq(BaseModel):
    owner_name: str
    credits: int = 1000
    target_project: str = "both"

@app.get("/")
async def status():
    return {"status": "online", "dbs": [n for n, _ in db_apps], "groq_keys": len(GROQ_KEYS), "zai": bool(ZAI_KEY)}

@app.post("/admin/generate-key")
async def gen_key(req: KeyReq, x_admin_secret: str = Header(...)):
    if x_admin_secret != ADMIN_KEY:
        raise HTTPException(status_code=403, detail="Wrong admin secret")
    key = f"sk_lang_{uuid.uuid4().hex}"
    data = {"api_key": key, "owner_name": req.owner_name, "credits": req.credits, "total_used": 0, "is_active": True, "created_at": datetime.utcnow().isoformat()}
    saved = []
    for name, db in db_apps:
        if req.target_project == "both" or req.target_project == name:
            db.collection("api_keys").document(key).set(data)
            saved.append(name)
    return {"status": "success", "api_key": key, "credits": req.credits, "saved_in": saved}

@app.post("/v1/translate/text")
async def trans_text(req: TextReq, x_api_key: str = Header(...)):
    rem = check_and_deduct(x_api_key, 1)
    out = await translate_core(req.text, req.source_lang, req.target_lang)
    audio = await make_tts(out, req.target_lang) if req.with_audio else None
    return {"status": "success", "translated_text": out, "audio_base64": audio, "remaining_credits": rem}

@app.post("/v1/translate/audio")
async def trans_audio(file: UploadFile = File(...), source_lang: str = Form("ar-TN"), target_lang: str = Form("en"), with_audio: bool = Form(True), x_api_key: str = Header(...)):
    rem = check_and_deduct(x_api_key, 2)
    ext = os.path.splitext(file.filename)[1] if file.filename else ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(await file.read())
        path = tmp.name
    try:
        hint = "كلام باللهجة التونسية الدارجة: شنوة، برشا، يعيشك، توا، فماش، باهي، علاش، كيفاش." if source_lang == "ar-TN" else ""
        with open(path, "rb") as f:
            tr = await get_groq().audio.transcriptions.create(model="whisper-large-v3-turbo", file=f, language=source_lang.split("-")[0], prompt=hint)
        rec = tr.text.strip()
        out = await translate_core(rec, source_lang, target_lang, from_audio=True)
        audio = await make_tts(out, target_lang) if with_audio else None
        return {"status": "success", "recognized_text": rec, "translated_text": out, "audio_base64": audio, "remaining_credits": rem}
    finally:
        if os.path.exists(path):
            os.remove(path)
