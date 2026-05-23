import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import requests
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = Path(__file__).resolve().parent
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "bge-m3"
GENERATE_MODEL = "llama3.2"
TOP_RESULTS = 5


def ollama_post(endpoint, payload):
    try:
        response = requests.post(f"{OLLAMA_URL}{endpoint}", json=payload, timeout=120)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            "Ollama is not running. Open a terminal and run: ollama serve"
        ) from exc
    except requests.exceptions.HTTPError as exc:
        model = payload.get("model", "the required model")
        raise RuntimeError(f"Ollama error. If the model is missing, run: ollama pull {model}") from exc
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"Ollama request failed: {exc}") from exc


def create_embedding(text_list):
    response = ollama_post("/api/embed", {"model": EMBED_MODEL, "input": text_list})
    return response["embeddings"]


def generate_answer(question):
    embeddings_path = BASE_DIR / "embeddings.joblib"
    if not embeddings_path.exists():
        raise RuntimeError("embeddings.joblib was not found. Run: python3 preprocess_json.py")

    df = joblib.load(embeddings_path)
    question_embedding = create_embedding([question])[0]
    similarities = cosine_similarity(np.vstack(df["embedding"]), [question_embedding]).flatten()
    top_indexes = similarities.argsort()[::-1][:TOP_RESULTS]
    chunks = df.loc[top_indexes]

    prompt = f'''I am teaching web development in my Sigma web development course. Here are video subtitle chunks containing video title, video number, start time in seconds, end time in seconds, the text at that time:

{chunks[["title", "number", "start", "end", "text"]].to_json(orient="records")}
---------------------------------
"{question}"
User asked this question related to the video chunks, you have to answer in a human way (dont mention the above format, its just for you) where and how much content is taught in which video (in which video and at what timestamp) and guide the user to go to that particular video. If user asks unrelated question, tell him that you can only answer questions related to the course
'''
    (BASE_DIR / "prompt.txt").write_text(prompt)
    answer = ollama_post(
        "/api/generate",
        {"model": GENERATE_MODEL, "prompt": prompt, "stream": False},
    )["response"]
    (BASE_DIR / "response.txt").write_text(answer)
    return answer


HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Course RAG Assistant</title>
  <style>
    :root {
      --bg: #f6f8fc;
      --card: rgba(255, 255, 255, 0.88);
      --card-solid: #ffffff;
      --text: #101828;
      --muted: #667085;
      --line: rgba(137, 151, 174, 0.28);
      --primary: #2563eb;
      --primary-2: #7c3aed;
      --bubble: #f7f8fb;
      --danger: #b42318;
      --shadow: 0 24px 70px rgba(31, 41, 55, 0.13);
      --focus: 0 0 0 4px rgba(37, 99, 235, 0.14);
    }

    * {
      box-sizing: border-box;
    }

    body {
      margin: 0;
      min-height: 100vh;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: var(--text);
      background:
        radial-gradient(circle at top left, rgba(124, 58, 237, 0.13), transparent 32rem),
        radial-gradient(circle at bottom right, rgba(37, 99, 235, 0.16), transparent 30rem),
        linear-gradient(135deg, #f8fafc 0%, #eef4ff 55%, #f6f1ff 100%);
    }

    body::before {
      content: "";
      position: fixed;
      inset: 0;
      pointer-events: none;
      background-image: linear-gradient(rgba(255, 255, 255, 0.42) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255, 255, 255, 0.42) 1px, transparent 1px);
      background-size: 44px 44px;
      mask-image: linear-gradient(to bottom, rgba(0, 0, 0, 0.55), transparent 70%);
    }

    main {
      width: min(940px, calc(100% - 32px));
      min-height: 100vh;
      margin: 0 auto;
      display: grid;
      place-items: center;
      padding: 42px 0;
      position: relative;
    }

    .shell {
      width: 100%;
      background: var(--card);
      border: 1px solid rgba(255, 255, 255, 0.74);
      border-radius: 16px;
      box-shadow: var(--shadow);
      backdrop-filter: blur(18px);
      overflow: hidden;
    }

    .header {
      padding: 34px 34px 24px;
      border-bottom: 1px solid var(--line);
      background: linear-gradient(180deg, rgba(255, 255, 255, 0.78), rgba(255, 255, 255, 0.42));
    }

    .badge {
      width: 44px;
      height: 44px;
      display: grid;
      place-items: center;
      border-radius: 14px;
      color: #fff;
      background: linear-gradient(135deg, var(--primary), var(--primary-2));
      box-shadow: 0 14px 28px rgba(79, 70, 229, 0.27);
      margin-bottom: 18px;
    }

    h1 {
      margin: 0;
      font-size: clamp(30px, 4vw, 44px);
      line-height: 1.15;
      letter-spacing: 0;
      font-weight: 780;
    }

    .subtitle {
      max-width: 620px;
      margin: 12px 0 0;
      color: var(--muted);
      font-size: 16px;
      line-height: 1.6;
    }

    .content {
      padding: 28px 34px 34px;
    }

    form {
      display: grid;
      gap: 14px;
    }

    .input-wrap {
      position: relative;
    }

    textarea {
      width: 100%;
      min-height: 152px;
      resize: vertical;
      padding: 18px 18px 18px 52px;
      border: 1px solid var(--line);
      border-radius: 14px;
      outline: none;
      color: var(--text);
      background: rgba(255, 255, 255, 0.92);
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.7);
      font: inherit;
      font-size: 16px;
      line-height: 1.55;
      transition: border-color 180ms ease, box-shadow 180ms ease, background 180ms ease;
    }

    textarea::placeholder {
      color: #98a2b3;
    }

    textarea:focus {
      border-color: rgba(37, 99, 235, 0.72);
      box-shadow: var(--focus);
      background: #fff;
    }

    .input-icon {
      position: absolute;
      left: 18px;
      top: 19px;
      width: 20px;
      height: 20px;
      color: #667085;
      pointer-events: none;
    }

    .actions {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      flex-wrap: wrap;
    }

    .hint {
      color: var(--muted);
      font-size: 13px;
    }

    button {
      display: inline-flex;
      align-items: center;
      gap: 9px;
      border: 0;
      border-radius: 12px;
      background: linear-gradient(135deg, var(--primary), var(--primary-2));
      color: #fff;
      padding: 12px 18px;
      font: inherit;
      font-weight: 720;
      cursor: pointer;
      box-shadow: 0 14px 30px rgba(79, 70, 229, 0.25);
      transition: transform 180ms ease, box-shadow 180ms ease, opacity 180ms ease;
    }

    button:hover:not(:disabled) {
      transform: translateY(-1px) scale(1.02);
      box-shadow: 0 18px 38px rgba(79, 70, 229, 0.33);
    }

    button:active:not(:disabled) {
      transform: translateY(0) scale(0.99);
    }

    button:disabled {
      opacity: 0.72;
      cursor: wait;
    }

    .button-icon {
      width: 18px;
      height: 18px;
    }

    .spinner {
      display: none;
      width: 17px;
      height: 17px;
      border: 2px solid rgba(255, 255, 255, 0.45);
      border-top-color: #fff;
      border-radius: 999px;
      animation: spin 800ms linear infinite;
    }

    button.loading .button-icon {
      display: none;
    }

    button.loading .spinner {
      display: block;
    }

    #answer {
      margin-top: 24px;
      padding: 22px;
      min-height: 110px;
      border: 1px solid var(--line);
      border-radius: 16px;
      background: var(--bubble);
      box-shadow: 0 10px 30px rgba(31, 41, 55, 0.06);
      color: #1f2937;
      line-height: 1.72;
      white-space: pre-wrap;
      opacity: 1;
      transform: translateY(0);
      transition: opacity 240ms ease, transform 240ms ease, background 180ms ease;
    }

    #answer.fade {
      opacity: 0;
      transform: translateY(8px);
    }

    #answer.error {
      color: var(--danger);
      background: #fff5f5;
      border-color: rgba(180, 35, 24, 0.22);
    }

    .answer-top {
      display: flex;
      align-items: center;
      gap: 10px;
      margin-bottom: 10px;
      color: var(--muted);
      font-size: 13px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }

    .answer-dot {
      width: 9px;
      height: 9px;
      border-radius: 999px;
      background: linear-gradient(135deg, var(--primary), var(--primary-2));
    }

    @keyframes spin {
      to { transform: rotate(360deg); }
    }

    @media (max-width: 640px) {
      main {
        width: min(100% - 20px, 940px);
        padding: 20px 0;
        place-items: start center;
      }

      .header,
      .content {
        padding-left: 20px;
        padding-right: 20px;
      }

      .header {
        padding-top: 24px;
      }

      textarea {
        min-height: 140px;
        padding-left: 46px;
      }

      .actions {
        align-items: stretch;
      }

      button {
        width: 100%;
        justify-content: center;
      }
    }
  </style>
</head>
<body>
  <main>
    <section class="shell" aria-label="Course RAG Assistant">
      <header class="header">
        <div class="badge" aria-hidden="true">
          <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
            <path d="M12 3l1.35 4.29L17.5 9l-4.15 1.71L12 15l-1.35-4.29L6.5 9l4.15-1.71L12 3z" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/>
            <path d="M18.5 13l.72 2.28L21.5 16l-2.28.72L18.5 19l-.72-2.28L15.5 16l2.28-.72L18.5 13z" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/>
            <path d="M5.5 14l.55 1.75L7.8 16.3l-1.75.55L5.5 18.6l-.55-1.75-1.75-.55 1.75-.55L5.5 14z" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/>
          </svg>
        </div>
        <h1>Course RAG Assistant</h1>
        <p class="subtitle">Ask a topic from your web development course and get the exact video guidance with timestamps.</p>
      </header>

      <div class="content">
        <form id="question-form">
          <div class="input-wrap">
            <svg class="input-icon" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path d="M11 19a8 8 0 1 1 5.29-14.01A8 8 0 0 1 11 19z" stroke="currentColor" stroke-width="2"/>
              <path d="M20 20l-3.6-3.6" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
            </svg>
            <textarea id="question" placeholder="Example: where is html tag taught?"></textarea>
          </div>
          <div class="actions">
            <span class="hint">Powered by your local embeddings and Ollama models.</span>
            <button id="ask" type="submit">
              <svg class="button-icon" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <path d="M5 12h14" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
                <path d="M13 6l6 6-6 6" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
              </svg>
              <span class="spinner" aria-hidden="true"></span>
              <span class="button-text">Ask Assistant</span>
            </button>
          </div>
        </form>

        <div id="answer">
          <div class="answer-top"><span class="answer-dot"></span>Assistant</div>
          Ready when you are.
        </div>
      </div>
    </section>
  </main>
  <script>
    const form = document.querySelector("#question-form");
    const question = document.querySelector("#question");
    const answer = document.querySelector("#answer");
    const ask = document.querySelector("#ask");
    const buttonText = document.querySelector(".button-text");

    function setAnswer(text, isError = false) {
      answer.className = "fade";
      window.setTimeout(() => {
        answer.className = isError ? "error" : "";
        answer.innerHTML = `<div class="answer-top"><span class="answer-dot"></span>Assistant</div>${escapeHtml(text)}`;
      }, 160);
    }

    function escapeHtml(value) {
      return value
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const text = question.value.trim();
      if (!text) return;
      ask.disabled = true;
      ask.classList.add("loading");
      buttonText.textContent = "Thinking";
      setAnswer("Searching the course and preparing your answer...");
      try {
        const response = await fetch("/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: text })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Request failed");
        setAnswer(data.answer);
      } catch (error) {
        setAnswer(error.message, true);
      } finally {
        ask.disabled = false;
        ask.classList.remove("loading");
        buttonText.textContent = "Ask Assistant";
      }
    });
  </script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if urlparse(self.path).path != "/":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(HTML.encode("utf-8"))

    def do_POST(self):
        if urlparse(self.path).path != "/ask":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            question = str(payload.get("question", "")).strip()
            if not question:
                raise RuntimeError("Please enter a question.")
            body = {"answer": generate_answer(question)}
            status = 200
        except Exception as exc:
            body = {"error": str(exc)}
            status = 500

        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        print(f"{self.address_string()} - {format % args}")


def main():
    server = ThreadingHTTPServer(("localhost", 8000), Handler)
    print("Website running at http://localhost:8000")
    server.serve_forever()


if __name__ == "__main__":
    main()
