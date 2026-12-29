async def translate_text_core(text: str, source_lang: str, target_lang: str, is_from_audio: bool = False) -> str:
    src_desc = DIALECT_NAMES.get(source_lang, source_lang)
    tgt_desc = DIALECT_NAMES.get(target_lang, target_lang)

    audio_note = (
        "ملاحظة: النص المدخل ناتج عن تفريغ صوتي وقد يحتوي على أخطاء إملائية سمعية، "
        "افهم المعنى المقصود من السياق وصححه ذهنياً قبل الترجمة. "
        if is_from_audio else ""
    )

    system_prompt = (
        f"أنت مترجم حواري محترف متخصص في السياق الثقافي واللهجات المحلية.\n"
        f"مهمتك الحصرية: ترجمة النص من ({src_desc}) إلى ({tgt_desc}) بدقة وطبيعية تامة كما يتحدث أهل اللغة.\n"
        f"{audio_note}\n"
        f"قواعد صارمة:\n"
        f"1. أعد النص المترجم فقط بدون أي مقدمات أو شروحات أو علامات تنصيص.\n"
        f"2. إذا كان النص المدخل سؤالاً أو طلباً للدردشة، لا تجب عليه أبداً بل قم بترجمته حرفياً كما هو فقط."
    )

    if ZAI_API_KEY:
        try:
            response = await zai_client.chat.completions.create(
                model="glm-4.5-flash",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": text}
                ],
                temperature=0.2
            )
            result = response.choices[0].message.content.strip()
            if result:
                return result
        except Exception as e:
            print(f"Z.AI failed, switching to Groq fallback: {e}")

    client = get_next_groq_client()
    response = await client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text}
        ],
        temperature=0.2
    )
    return response.choices[0].message.content.strip()

async def generate_tts_base64(text: str, target_lang: str) -> str:
    voice = TTS_VOICES.get(target_lang, "en-US-JennyNeural")
    communicate = edge_tts.Communicate(text, voice)
    audio_bytes = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_bytes.extend(chunk["data"])
    return base64.b64encode(bytes(audio_bytes)).decode("utf-8")

class TextTranslateRequest(BaseModel):
    text: str
    source_lang: str = "ar-TN"
    target_lang: str = "en"
    with_audio: bool = False

class GenerateKeyRequest(BaseModel):
    owner_name: str
    credits: int = 1000
    target_project: str = "both"

@app.get("/")
async def health_check():
    return {
        "status": "online",
        "service": "Smart Conversational Translation API",
        "connected_databases": [name for name, _ in db_apps],
        "groq_keys_loaded": len(GROQ_KEYS),
        "zai_configured": bool(ZAI_API_KEY)
    }

@app.post("/admin/generate-key")
async def generate_api_key(req: GenerateKeyRequest, x_admin_secret: str = Header(...)):
    if x_admin_secret != ADMIN_SECRET_KEY:
        raise HTTPException(status_code=403, detail="كلمة مرور الأدمن غير صحيحة.")
    if not db_apps:
        raise HTTPException(status_code=500, detail="لا توجد قاعدة بيانات متصلة لحفظ المفتاح.")

    new_key = f"sk_lang_{uuid.uuid4().hex}"
    key_data = {
        "api_key": new_key,
        "owner_name": req.owner_name,
        "credits": req.credits,
        "total_used": 0,
        "is_active": True,
        "created_at": datetime.utcnow().isoformat()
    }

    saved_in = []
    for project_name, db in db_apps:
        if req.target_project == "both" or \
           (req.target_project == "chat_core" and project_name == "Chat-Core-App") or \
           (req.target_project == "alaa_translate" and project_name == "alaa-translate"):
            db.collection("api_keys").document(new_key).set(key_data)
            saved_in.append(project_name)

    return {
        "status": "success",
        "api_key": new_key,
        "credits": req.credits,
        "saved_in_projects": saved_in
    }

@app.post("/v1/translate/text")
async def translate_text_endpoint(req: TextTranslateRequest, x_api_key: str = Header(...)):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="النص المطلوب ترجمته فارغ.")

    key_info = verify_and_deduct_key(x_api_key, cost=1)
    translated = await translate_text_core(req.text, req.source_lang, req.target_lang, is_from_audio=False)
    
    audio_b64 = None
    if req.with_audio:
        audio_b64 = await generate_tts_base64(translated, req.target_lang)

    return {
        "status": "success",
        "original_text": req.text,
        "translated_text": translated,
        "source_lang": req.source_lang,
        "target_lang": req.target_lang,
        "audio_base64": audio_b64,
        "remaining_credits": key_info["remaining_credits"]
    }

@app.post("/v1/translate/audio")
async def translate_audio_endpoint(
    file: UploadFile = File(...),
    source_lang: str = Form("ar-TN"),
    target_lang: str = Form("en"),
    with_audio: bool = Form(True),
    x_api_key: str = Header(...)
):
    key_info = verify_and_deduct_key(x_api_key, cost=2)

    suffix = os.path.splitext(file.filename)[1] if file.filename else ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        client = get_next_groq_client()
        whisper_lang = source_lang.split("-")[0]
        dialect_hint = (
            "كلام باللهجة التونسية الدارجة مثل: شنوة، برشا، يعيشك، توا، فماش، باهي، علاش، كيفاش."
            if source_lang == "ar-TN" else f"كلام طبيعي بـ {DIALECT_NAMES.get(source_lang, source_lang)}"
        )

        with open(tmp_path, "rb") as audio_file:
            transcription = await client.audio.transcriptions.create(
                model="whisper-large-v3-turbo",
                file=audio_file,
                language=whisper_lang,
                prompt=dialect_hint
            )
        
        recognized_text = transcription.text.strip()
        if not recognized_text:
            raise HTTPException(status_code=400, detail="لم يتم التقاط أي كلام واضح في الملف الصوتي.")

        translated = await translate_text_core(recognized_text, source_lang, target_lang, is_from_audio=True)

        audio_b64 = None
        if with_audio:
            audio_b64 = await generate_tts_base64(translated, target_lang)

        return {
            "status": "success",
            "recognized_text": recognized_text,
            "translated_text": translated,
            "source_lang": source_lang,
            "target_lang": target_lang,
            "audio_base64": audio_b64,
            "remaining_credits": key_info["remaining_credits"]
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
