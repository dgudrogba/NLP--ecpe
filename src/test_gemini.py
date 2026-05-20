import os
from google import genai

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("NO API KEY")
    raise SystemExit

client = genai.Client(api_key=api_key)

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="안녕. 한국어로 한 문장만 답해줘."
)

print(response.text)