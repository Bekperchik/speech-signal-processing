import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from fastdtw import fastdtw
from scipy.spatial.distance import euclidean


# Q1. Extract MFCCs

sr = 16000
ref, _ = librosa.load("reference.wav", sr=sr)

hop = 160

mfcc20 = librosa.feature.mfcc(
    y=ref,
    sr=sr,
    n_fft=320,
    win_length=320,
    hop_length=hop
)

mfcc30 = librosa.feature.mfcc(
    y=ref,
    sr=sr,
    n_fft=480,
    win_length=480,
    hop_length=hop
)

mfcc40 = librosa.feature.mfcc(
    y=ref,
    sr=sr,
    n_fft=640,
    win_length=640,
    hop_length=hop
)

print("20 ms:", mfcc20.shape)
print("30 ms:", mfcc30.shape)
print("40 ms:", mfcc40.shape)


plt.figure(figsize=(10, 4))
librosa.display.specshow(
    mfcc20,
    sr=sr,
    hop_length=hop,
    x_axis="time"
)
plt.colorbar()
plt.title("MFCC - 20 ms")
plt.tight_layout()
plt.savefig("mfcc20.png")
plt.show()


plt.figure(figsize=(10, 4))
librosa.display.specshow(
    mfcc30,
    sr=sr,
    hop_length=hop,
    x_axis="time"
)
plt.colorbar()
plt.title("MFCC - 30 ms")
plt.tight_layout()
plt.savefig("mfcc30.png")
plt.show()


plt.figure(figsize=(10, 4))
librosa.display.specshow(
    mfcc40,
    sr=sr,
    hop_length=hop,
    x_axis="time"
)
plt.colorbar()
plt.title("MFCC - 40 ms")
plt.tight_layout()
plt.savefig("mfcc40.png")
plt.show()


# Q2. Resample my recording to 16 kHz and 24-bit

my, _ = librosa.load("my_voice.wav", sr=sr)

sf.write(
    "my_voice_16k.wav",
    my,
    sr,
    subtype="PCM_24"
)

print(sf.info("my_voice_16k.wav"))


# Q3. Pitch Estimation

hop = 200

ref, _ = librosa.load("reference.wav", sr=sr)
my, _ = librosa.load("my_voice_16k.wav", sr=sr)


# Reference pitch

f0_ref = librosa.yin(
    ref,
    fmin=50,
    fmax=500,
    sr=sr,
    hop_length=hop
)

time_ref = librosa.times_like(
    f0_ref,
    sr=sr,
    hop_length=hop
)

plt.figure(figsize=(10, 4))
plt.plot(time_ref, f0_ref)
plt.xlabel("Time (s)")
plt.ylabel("Pitch (Hz)")
plt.title("Pitch Trajectory - Reference")
plt.tight_layout()
plt.savefig("pitch_reference.png")
plt.show()


# My recording pitch

f0_my = librosa.yin(
    my,
    fmin=50,
    fmax=500,
    sr=sr,
    hop_length=hop
)

time_my = librosa.times_like(
    f0_my,
    sr=sr,
    hop_length=hop
)

plt.figure(figsize=(10, 4))
plt.plot(time_my, f0_my)
plt.xlabel("Time (s)")
plt.ylabel("Pitch (Hz)")
plt.title("Pitch Trajectory - My Recording")
plt.tight_layout()
plt.savefig("pitch_myvoice.png")
plt.show()


# Q4. Dynamic Time Warping

mel_ref = librosa.feature.melspectrogram(
    y=ref,
    sr=sr,
    hop_length=hop,
    n_mels=40
)

mel_my = librosa.feature.melspectrogram(
    y=my,
    sr=sr,
    hop_length=hop,
    n_mels=40
)

mel_ref_db = librosa.power_to_db(
    mel_ref,
    ref=np.max
)

mel_my_db = librosa.power_to_db(
    mel_my,
    ref=np.max
)


distance, path = fastdtw(
    mel_ref_db.T,
    mel_my_db.T,
    dist=euclidean
)

print("DTW distance:", distance)
print("Path length:", len(path))


# Align both mel-spectrograms

ref_frames = [p[0] for p in path]
my_frames = [p[1] for p in path]

aligned_ref = mel_ref_db[:, ref_frames]
aligned_my = mel_my_db[:, my_frames]


plt.figure(figsize=(10, 4))
librosa.display.specshow(
    aligned_ref,
    sr=sr,
    hop_length=hop,
    x_axis="time",
    y_axis="mel"
)
plt.colorbar(format="%+2.0f dB")
plt.title("Aligned Mel-Spectrogram - Reference")
plt.tight_layout()
plt.savefig("aligned_reference.png")
plt.show()


plt.figure(figsize=(10, 4))
librosa.display.specshow(
    aligned_my,
    sr=sr,
    hop_length=hop,
    x_axis="time",
    y_axis="mel"
)
plt.colorbar(format="%+2.0f dB")
plt.title("Aligned Mel-Spectrogram - My Recording")
plt.tight_layout()
plt.savefig("aligned_myvoice.png")
plt.show()


# Q4.2 Find "Commission" in my recording

start_ref = librosa.time_to_frames(
    3.1,
    sr=sr,
    hop_length=hop
)

end_ref = librosa.time_to_frames(
    3.4,
    sr=sr,
    hop_length=hop
)

commission_frames = []

for ref_frame, my_frame in path:
    if start_ref <= ref_frame <= end_ref:
        commission_frames.append(my_frame)

start_my = min(commission_frames)
end_my = max(commission_frames)

start_time = librosa.frames_to_time(
    start_my,
    sr=sr,
    hop_length=hop
)

end_time = librosa.frames_to_time(
    end_my,
    sr=sr,
    hop_length=hop
)

print(
    "Commission:",
    round(start_time, 3),
    "to",
    round(end_time, 3),
    "seconds"
)