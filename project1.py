import numpy as np
from scipy.signal import find_peaks
from pydub import AudioSegment
from scipy.io import wavfile

fs = 48000
p = np.random.randn(4096) # white-noise preamble
tx = np.concatenate([p, p, p,p])  #back-to-back preambles


# normalize and convert to 16-bit PCM
tx = tx / np.max(np.abs(tx))
audio = (tx * 32767).astype(np.int16)

seg = AudioSegment(
    audio.tobytes(),
    frame_rate=fs,
    sample_width=2,  # 16-bit
    channels=1
)

seg.export("signal.mp3", format="mp3")

fs, data = wavfile.read("recording.wav")
if data.dtype == np.int16:
    rx_block = data.astype(np.float32) / 32768.0
else:
    rx_block = data.astype(np.float32)

# if stereo, take one channel
if rx_block.ndim > 1:
    rx_block = rx_block[:, 0]



X = np.fft.fft(p)
Y = np.fft.fft(rx_block) 
H = Y / (X + 1e-8)
h = np.fft.ifft(H)

mag = np.abs(h)


peaks, _ = find_peaks(mag)
idx = peaks[np.argsort(mag[peaks])[-2:]]
gap = min(abs(idx[1] - idx[0]), len(h) - abs(idx[1] - idx[0]))
extra_path = 343.0 * gap / fs
wall_distance = extra_path / 2.0

print(wall_distance)