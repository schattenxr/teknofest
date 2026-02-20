import sounddevice as sd
import numpy as np
import tkinter as tk
import librosa

sample_rate = 44100
audio_data = []
stream = None

def callback(indata, frames, time, status):
    audio_data.append(indata.copy())

def start_recording():
    global stream, audio_data
    audio_data = []
    status_label.config(text="🎤 Kayıt Başladı...", fg="green")
    stream = sd.InputStream(samplerate=sample_rate, channels=1, callback=callback)
    stream.start()

def stop_recording():
    global stream
    if stream:
        stream.stop()
        stream.close()
    status_label.config(text="⏹ Kayıt Durduruldu", fg="red")
    analyze_audio()

def analyze_audio():
    if len(audio_data) == 0:
        result_label.config(text="Kayıt yok!")
        return
    
    # Ses verisini birleştir
    audio = np.concatenate(audio_data).flatten()

    # --- SES SEVİYESİ (STRES) ---
    volume = np.linalg.norm(audio) / len(audio)

    if volume < 0.01:
        stress_result = "🟢 Düşük stres"
    elif volume < 0.03:
        stress_result = "🟡 Orta stres"
    else:
        stress_result = "🔴 Yüksek stres"

    # --- PITCH ANALİZİ ---
    f0, voiced_flag, voiced_probs = librosa.pyin(
        audio,
        fmin=librosa.note_to_hz('C2'),
        fmax=librosa.note_to_hz('C7')
    )

    f0_clean = f0[~np.isnan(f0)]

    if len(f0_clean) > 0:
        avg_pitch = np.mean(f0_clean)
        pitch_result = f"{round(avg_pitch,2)} Hz"
    else:
        pitch_result = "Pitch bulunamadı"

    result_label.config(
        text=f"Stres: {stress_result}\nOrtalama Pitch: {pitch_result}"
    )

# ---------------- GUI ----------------

root = tk.Tk()
root.title("Stres + Pitch Analizi AI")

start_button = tk.Button(root, text="🎤 Başlat", command=start_recording, width=20)
start_button.pack(pady=10)

stop_button = tk.Button(root, text="⏹ Durdur", command=stop_recording, width=20)
stop_button.pack(pady=10)

status_label = tk.Label(root, text="Hazır", font=("Arial", 12))
status_label.pack(pady=10)

result_label = tk.Label(root, text="Sonuç burada görünecek", font=("Arial", 14))
result_label.pack(pady=20)

root.mainloop()
