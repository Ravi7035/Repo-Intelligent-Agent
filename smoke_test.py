r"""Phase 0 smoke test: verify Groq API key and model access.

Run: .venv\Scripts\python.exe smoke_test.py
"""
import os
import sys

from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GROQ_API_KEY", "").strip()
if not api_key or api_key == "your_groq_api_key_here":
    print("FAIL: GROQ_API_KEY is not set.")
    print("1. Get a free key at https://console.groq.com")
    print("2. Open .env in this folder and replace the placeholder value.")
    print("3. Re-run: .venv\\Scripts\\python.exe smoke_test.py")
    sys.exit(1)

from groq import Groq

client = Groq(api_key=api_key)

for model in ("openai/gpt-oss-120b", "openai/gpt-oss-20b"):
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Say hello in exactly one short sentence."}],
            max_tokens=500,
        )
        print(f"PASS: model={model}")
        print(f"Reply: {resp.choices[0].message.content.strip()}")
        break
    except Exception as exc:
        print(f"Model {model} failed: {exc}")
else:
    print("FAIL: No Groq model responded. Check key validity / rate limits.")
    sys.exit(1)
