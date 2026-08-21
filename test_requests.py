import requests

try:
    r = requests.get("https://api.openai.com/v1/models", timeout=10)
    print("REQUESTS OK - status:", r.status_code)
except Exception as e:
    print("REQUESTS ÉCHEC :", type(e).__name__, "-", e)