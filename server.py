#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
簡易版 STT WebSocket Server

流程：
1. 等待 client 連線（例如你的 01_run_STT_client.py）
2. 收到一個字串（音檔路徑，例如 ./King-ASR-044_Speaker0992_001.wav）
3. 用 Whisper 模型做語音辨識
4. 把辨識文字回傳給 client
"""

import argparse
import asyncio
import os

import websockets  # 你已經安裝過 websockets
import whisper     # 需要在環境裡 pip install openai-whisper


# ----------------- 參數設定 -----------------

parser = argparse.ArgumentParser()
parser.add_argument("--address", default="0.0.0.0", help="Server 監聽的 IP")
parser.add_argument("--port", type=int, default=17380, help="Server 監聽的 Port")
parser.add_argument("--model", default="small",
                    help="Whisper 模型名稱（tiny, base, small, medium, large 等）")
args = parser.parse_args()


# ----------------- 載入 Whisper 模型 -----------------

print(f"[INFO] Loading Whisper model: {args.model} ... 這可能會花一點時間")
model = whisper.load_model(args.model)
print("[INFO] Whisper model loaded.")


# ----------------- WebSocket 處理函式 -----------------

async def handle_connection(websocket):
    """
    每當有一個 client 連進來，就會呼叫這個 coroutine。
    client（01_run_STT_client.py）會送一個「音檔路徑」字串過來。
    我們跑完 STT 後，把結果文字送回去。
    """
    async for message in websocket:
        audio_path = message.strip()
        print(f"[INFO] 收到音檔路徑: {audio_path}")

        # 檢查檔案是否存在（相對路徑會以啟動 server 的目錄為基準）
        if not os.path.exists(audio_path):
            error_msg = f"[ERROR] 找不到音檔: {audio_path}"
            print(error_msg)
            await websocket.send(error_msg)
            continue

        try:
            print(f"[INFO] 開始辨識: {audio_path}")
            # Whisper 進行辨識（language=None 會自動偵測語言，可改成 'zh' 等）
            result = model.transcribe(audio_path)
            text = (result.get("text") or "").strip()

            print(f"[INFO] 完成辨識: {audio_path}")
            print(f"[INFO] 文字結果: {text}")

            # 把文字結果回傳給 client
            await websocket.send(text if text else "[WARN] 沒有辨識出任何文字")

        except Exception as e:
            error_msg = f"[ERROR] 辨識過程發生錯誤: {e}"
            print(error_msg)
            await websocket.send(error_msg)


# ----------------- 主程式：啟動 WebSocket Server -----------------

async def main():
    async with websockets.serve(handle_connection, args.address, args.port):
        print(f"[INFO] STT WebSocket server 已啟動，位址: ws://{args.address}:{args.port}")
        print("[INFO] 按 Ctrl + C 可以停止 server。")
        # 讓 server 一直跑，不會自己結束
        await asyncio.Future()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[INFO] 收到中斷訊號，關閉 STT server。")
