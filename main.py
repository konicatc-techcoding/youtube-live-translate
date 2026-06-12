import asyncio
import json
import logging
from contextlib import suppress

import yt_dlp
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="YouTube Live Translate")
app.mount("/static", StaticFiles(directory="static"), name="static")

MODEL = "gemini-3.5-live-translate-preview"
PCM_CHUNK_SIZE = 3200  # 100ms @ 16kHz mono 16-bit


def get_youtube_audio_url(youtube_url: str) -> str:
    ydl_opts = {
        "format": "bestaudio/best",
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(youtube_url, download=False)
        if not info:
            raise ValueError("無法解析 YouTube 網址")
        stream_url = info.get("url")
        if not stream_url:
            raise ValueError("無法取得音訊串流網址")
        return stream_url


async def start_ffmpeg(stream_url: str) -> asyncio.subprocess.Process:
    process = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-re",
        "-i",
        stream_url,
        "-f",
        "s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-acodec",
        "pcm_s16le",
        "-loglevel",
        "error",
        "-",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    return process


async def send_pcm_to_gemini(session, process: asyncio.subprocess.Process) -> None:
    while True:
        pcm_data = await process.stdout.read(PCM_CHUNK_SIZE)
        if not pcm_data:
            break
        await session.send_realtime_input(
            audio=types.Blob(
                data=pcm_data,
                mime_type="audio/pcm;rate=16000",
            )
        )


async def receive_gemini_to_client(session, websocket: WebSocket) -> None:
    async for response in session.receive():
        if not response.server_content:
            continue

        content = response.server_content
        if content.input_transcription and content.input_transcription.text:
            text = content.input_transcription.text.strip()
            if text:
                await websocket.send_text(f"<O>{text}</O>")

        if content.output_transcription and content.output_transcription.text:
            text = content.output_transcription.text.strip()
            if text:
                await websocket.send_text(f"<T>{text}</T>")


async def cleanup_process(process: asyncio.subprocess.Process | None) -> None:
    if process is None:
        return
    if process.returncode is None:
        process.terminate()
        with suppress(asyncio.TimeoutError, ProcessLookupError):
            await asyncio.wait_for(process.wait(), timeout=3)
        if process.returncode is None:
            process.kill()
            await process.wait()
    if process.stderr:
        stderr = await process.stderr.read()
        if stderr:
            logger.warning("ffmpeg stderr: %s", stderr.decode(errors="replace"))


@app.get("/")
async def index():
    return FileResponse("static/index.html")


@app.websocket("/ws/translate")
async def websocket_translate(websocket: WebSocket):
    await websocket.accept()
    ffmpeg_process: asyncio.subprocess.Process | None = None

    try:
        raw = await websocket.receive_text()
        payload = json.loads(raw)
        api_key = payload.get("api_key", "").strip()
        youtube_url = payload.get("youtube_url", "").strip()
        topic = payload.get("topic", "").strip()

        if not api_key:
            await websocket.send_json({"type": "error", "message": "請提供 API Key"})
            return
        if not youtube_url:
            await websocket.send_json({"type": "error", "message": "請提供 YouTube 網址"})
            return

        await websocket.send_json({"type": "status", "message": "正在取得 YouTube 音訊串流..."})
        stream_url = await asyncio.to_thread(get_youtube_audio_url, youtube_url)

        await websocket.send_json({"type": "status", "message": "正在啟動 ffmpeg 轉檔..."})
        ffmpeg_process = await start_ffmpeg(stream_url)

        client = genai.Client(api_key=api_key)
        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            translation_config=types.TranslationConfig(
                target_language_code="zh-Hant",
                echo_target_language=True,
            ),
        )

        status_msg = "已連線 Gemini Live Translate"
        if topic:
            status_msg += f"（主題：{topic}）"
        await websocket.send_json({"type": "status", "message": status_msg})

        async with client.aio.live.connect(model=MODEL, config=config) as session:
            await asyncio.gather(
                send_pcm_to_gemini(session, ffmpeg_process),
                receive_gemini_to_client(session, websocket),
            )

        await websocket.send_json({"type": "status", "message": "翻譯結束"})

    except WebSocketDisconnect:
        logger.info("Client disconnected")
    except json.JSONDecodeError:
        await websocket.send_json({"type": "error", "message": "無效的 JSON 格式"})
    except yt_dlp.utils.DownloadError as exc:
        await websocket.send_json({"type": "error", "message": f"YouTube 錯誤：{exc}"})
    except FileNotFoundError:
        await websocket.send_json(
            {"type": "error", "message": "找不到 ffmpeg，請先安裝 ffmpeg 並加入 PATH"}
        )
    except Exception as exc:
        logger.exception("Translation error")
        with suppress(Exception):
            await websocket.send_json({"type": "error", "message": str(exc)})
    finally:
        await cleanup_process(ffmpeg_process)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
