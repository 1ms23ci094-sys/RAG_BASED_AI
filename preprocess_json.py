import os
import json
import sys
from pathlib import Path

import pandas as pd
import joblib
import requests


BASE_DIR = Path(__file__).resolve().parent
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "bge-m3"


def ollama_post(endpoint, payload):
    try:
        r = requests.post(f"{OLLAMA_URL}{endpoint}", json=payload, timeout=120)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        print(
            "Could not connect to Ollama at http://localhost:11434.\n"
            "Start Ollama first, then run this script again:\n"
            "  ollama serve\n\n"
            "Also make sure the embedding model is downloaded:\n"
            f"  ollama pull {EMBED_MODEL}"
        )
        sys.exit(1)
    except requests.exceptions.HTTPError as e:
        print(f"Ollama returned an HTTP error: {e}")
        print("If the model is missing, download it with:")
        print(f"  ollama pull {payload.get('model')}")
        sys.exit(1)
    except requests.exceptions.RequestException as e:
        print(f"Request to Ollama failed: {e}")
        sys.exit(1)

def create_embedding(text_list):
    # https://github.com/ollama/ollama/blob/main/docs/api.md#generate-embeddings
    response = ollama_post("/api/embed", {
        "model": EMBED_MODEL,
        "input": text_list
    })
    return response["embeddings"]


def main():
    json_dir = BASE_DIR / "jsons"
    jsons = sorted(json_dir.iterdir())
    my_dicts = []
    chunk_id = 0

    for json_file in jsons:
        if json_file.suffix != ".json":
            continue

        with open(json_file) as f:
            content = json.load(f)
        print(f"Creating Embeddings for {json_file.name}")
        embeddings = create_embedding([c["text"] for c in content["chunks"]])

        for i, chunk in enumerate(content["chunks"]):
            chunk["chunk_id"] = chunk_id
            chunk["embedding"] = embeddings[i]
            chunk_id += 1
            my_dicts.append(chunk)

    df = pd.DataFrame.from_records(my_dicts)
    joblib.dump(df, BASE_DIR / "embeddings.joblib")


if __name__ == "__main__":
    main()
