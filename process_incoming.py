import sys
from pathlib import Path

import joblib
import numpy as np
import requests
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = Path(__file__).resolve().parent
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "bge-m3"
GENERATE_MODEL = "llama3.2"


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
            "Also make sure these models are downloaded:\n"
            f"  ollama pull {EMBED_MODEL}\n"
            f"  ollama pull {GENERATE_MODEL}"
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


def inference(prompt):
    return ollama_post("/api/generate", {
        # "model": "deepseek-r1",
        "model": GENERATE_MODEL,
        "prompt": prompt,
        "stream": False
    })


def main():
    df = joblib.load(BASE_DIR / "embeddings.joblib")

    incoming_query = input("Ask a Question: ")
    question_embedding = create_embedding([incoming_query])[0]

    # Find similarities of question_embedding with other embeddings
    # print(np.vstack(df['embedding'].values))
    # print(np.vstack(df['embedding']).shape)
    similarities = cosine_similarity(np.vstack(df["embedding"]), [question_embedding]).flatten()
    # print(similarities)
    top_results = 5
    max_indx = similarities.argsort()[::-1][0:top_results]
    # print(max_indx)
    new_df = df.loc[max_indx]
    # print(new_df[["title", "number", "text"]])

    prompt = f'''I am teaching web development in my Sigma web development course. Here are video subtitle chunks containing video title, video number, start time in seconds, end time in seconds, the text at that time:

{new_df[["title", "number", "start", "end", "text"]].to_json(orient="records")}
---------------------------------
"{incoming_query}"
User asked this question related to the video chunks, you have to answer in a human way (dont mention the above format, its just for you) where and how much content is taught in which video (in which video and at what timestamp) and guide the user to go to that particular video. If user asks unrelated question, tell him that you can only answer questions related to the course
'''
    with open(BASE_DIR / "prompt.txt", "w") as f:
        f.write(prompt)

    response = inference(prompt)["response"]
    print(response)

    with open(BASE_DIR / "response.txt", "w") as f:
        f.write(response)
    # for index, item in new_df.iterrows():
    #     print(index, item["title"], item["number"], item["text"], item["start"], item["end"])


if __name__ == "__main__":
    main()
# End of this project.....
