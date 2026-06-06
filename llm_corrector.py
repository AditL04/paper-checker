import requests

def correct_ocr_text(text):

    prompt = f"""
Fix OCR mistakes in this student answer.
Do not change the meaning.
Return only the corrected sentence.

Text:
{text}
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "mistral",
            "prompt": prompt,
            "stream": False
        }
    )

    return response.json()["response"]