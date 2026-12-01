import os
from dotenv import load_dotenv
from sie_sdk import SIEClient

# Load variables from .env into os.environ
load_dotenv()

client = SIEClient(
    api_key=os.environ["SIE_API_KEY"],
    base_url="https://api.superlinked.com",  # Changed from https://superlinked.com
)

result = client.encode("BAAI/bge-m3", {"text": "Hello from SIE"})
print(len(result["dense"]), "dimensions")