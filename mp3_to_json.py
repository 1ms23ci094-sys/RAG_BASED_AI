import whisper
import json
import os

audios = [f for f in os.listdir("audios") if f.endswith((".mp3", ".wav", ".m4a"))] #in macOs there is some hidden folder so for our pure audio we take this or we can do modification in splitting below..
model = whisper.load_model("large-v2")

for audio in audios:
    number=audio.split("_")[0]
    title=audio.split("_")[1][:-4]
    print(number,title)
    result=model.transcribe(audio=f"audios/{audio}",
                            language="hi",
                            task="translate",
                            word_timestamps=False)
    chunks=[]
    for segment in result["segments"]:
        chunks.append({"number":number,"title":title,"start":segment["start"],"end":segment["end"],"text":segment["text"]})
    chunks_with_metadata={"chunks":chunks,"text":result["text"]}
    with open(f"jsons/{audio}.json","w") as f:
        json.dump(chunks_with_metadata,f)

