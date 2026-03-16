import requests

url = "http://localhost:8080/api/v1/documents"
headers = {"X-Tenant-ID": "default", "X-Workspace-ID": "default"}
try:
    response = requests.get(url, headers=headers)
    response.raise_for_status()
    docs = response.json().get("documents", [])
    print(f"Total documents: {len(docs)}")
    for d in docs:
        print(f"File: {d.get('title', 'Unknown')} | Entities: {d.get('entity_count', 0)}")
except Exception as e:
    print(f"Error: {e}")
