import httpx

try:
    r = httpx.get("https://api.groq.com", timeout=5)
    print("Groq is ACCESSIBLE ✓", r.status_code)
except Exception as e:
    print("Groq is BLOCKED ✗", e)