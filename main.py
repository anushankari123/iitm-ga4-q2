# main.py
import os
import base64
import re
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import google.generativeai as genai

app = FastAPI()

# CORS - required for Cloudflare Worker grader to call this
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-2.0-flash")

class ImageQARequest(BaseModel):
    image_base64: str
    question: str

class ImageQAResponse(BaseModel):
    answer: str

@app.post("/answer-image", response_model=ImageQAResponse)
async def answer_image(req: ImageQARequest):
    try:
        img_data = req.image_base64
        if "," in img_data and img_data.startswith("data:"):
            img_data = img_data.split(",", 1)[1]

        image_bytes = base64.b64decode(img_data)

        prompt = (
            f"Look at this image carefully and answer the following question. "
            f"Respond with ONLY the answer itself — no explanation, no extra words. "
            f"If the answer is a number, respond with just the number, no currency "
            f"symbols, no units, no commas as thousand separators.\n\n"
            f"Question: {req.question}"
        )

        response = model.generate_content([
            prompt,
            {"mime_type": "image/png", "data": image_bytes}
        ])

        answer_text = response.text.strip()

        # Clean up: strip currency symbols, commas, extra whitespace if it's numeric-looking
        cleaned = answer_text.strip().strip('"').strip("'")
        numeric_match = re.fullmatch(r"[$₹€£]?\s*[\d,]+\.?\d*", cleaned)
        if numeric_match:
            cleaned = re.sub(r"[$₹€£,\s]", "", cleaned)

        return ImageQAResponse(answer=cleaned)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    return {"status": "ok", "service": "Multimodal QA API"}