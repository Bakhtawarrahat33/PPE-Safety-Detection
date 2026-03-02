
import subprocess
import time
import os
import sys

# ─────────────────────────────────────────────
# Configuration — edit these two lines only
# ─────────────────────────────────────────────
VLC_PATH   = r"D:\VLC\vlc.exe"
RTSP_URL   = "rtsp://admin:Test1234@192.168.100.66:554/onvif1"

HTTP_PORT  = 8888
HTTP_URL   = f"http://localhost:{HTTP_PORT}/stream.mjpg"

# ─────────────────────────────────────────────
# In your dashboard/API, use:
#   "source": "http://localhost:8888/stream.mjpg"
# ─────────────────────────────────────────────

def build_cmd():
    return [
        VLC_PATH,
        "-I", "dummy",
        "--network-caching=100",       # 100ms input buffer
        "--live-caching=0",            # Zero live stream buffer
        "--sout-mux-caching=0",        # Zero output mux buffer (was ~1500ms default!)
        "--drop-late-frames",          # Drop stale frames — never queue them
        "--skip-frames",               # Skip decoding when falling behind
        "--rtsp-tcp",                  # TCP for reliability
        "--clock-jitter=0",
        "--clock-synchro=0",
        "--no-audio",                  # No audio = no A/V sync delay
        RTSP_URL,
        # Transcode to MJPEG served over HTTP (HTTP MJPEG works reliably with OpenCV)
        f"--sout=#transcode{{vcodec=mjpg,scale=0.5,fps=15,acodec=none}}:http{{mux=mpjpeg,dst=:{HTTP_PORT}/stream.mjpg}}",
        ":sout-keep",
    ]


def run_proxy():
    if not os.path.exists(VLC_PATH):
        print(f"❌ VLC not found at: {VLC_PATH}")
        return

    print("🚀 Starting VLC Low-Latency MJPEG Proxy...")
    print(f"   Camera Source : {RTSP_URL}")
    print(f"   Local Output  : {HTTP_URL}")
    print()
    print("   ✅ Use this URL in your dashboard:")
    print(f'      "source": "{HTTP_URL}"')
    print()

    while True:
        cmd = build_cmd()
        try:
            process = subprocess.Popen(cmd, stderr=subprocess.DEVNULL)
            print(f"✅ VLC Proxy Running (PID: {process.pid}) — Keep this window open!")

            while True:
                time.sleep(2)
                if process.poll() is not None:
                    print(f"⚠️  VLC exited (code {process.returncode}). Restarting in 3s...")
                    time.sleep(3)
                    break  # restart

        except KeyboardInterrupt:
            print("\n🛑 Stopping Proxy...")
            try:
                process.terminate()
            except Exception:
                pass
            break
        except Exception as e:
            print(f"❌ Error starting VLC: {e}")
            break


if __name__ == "__main__":
    run_proxy()
