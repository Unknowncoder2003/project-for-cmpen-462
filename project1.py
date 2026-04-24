import numpy as np
from scipy.signal import find_peaks
from pydub import AudioSegment
from scipy.io import wavfile
import sounddevice as sd
import matplotlib.pyplot as plt
fs = 48000
np.random.seed(10000)
p = np.random.randn(10000) # white-noise preamble
tx = np.concatenate([p] * 19)  #back-to-back preambles


# normalize and convert to 16-bit PCM
tx = tx / np.max(np.abs(tx))
audio = (tx * 32767).astype(np.int16)

seg = AudioSegment(
    audio.tobytes(),
    frame_rate=fs,
    sample_width=2,  # 16-bit
    channels=1
)

#seg.export("signal3.mp3", format="mp3")

#sd.play(tx, samplerate=48000)
#sd.wait()  

print("Done. Sound has been played. Can stop recording now")

audio = AudioSegment.from_file("recording6.m4a", format="m4a")

samples = np.array(audio.get_array_of_samples()).astype(np.float32)

# normalize (depends on bit depth)
#samples /= (1 << (8 * audio.sample_width - 1))
print(samples.shape)

# if stereo → reshape and take one channel
if audio.channels > 1:
    samples = samples.reshape((-1, audio.channels))
    samples = samples[:, 0]

fs = audio.frame_rate
rx_block = samples[10000:10000+10000] 
'''
fs, data = wavfile.read("recording.wav")
if data.dtype == np.int16:
    rx_block = data.astype(np.float32) / 32768.0
else:
    rx_block = data.astype(np.float32)

# if stereo, take one channel
if rx_block.ndim > 1:
    rx_block = rx_block[:, 0]
'''


X = np.fft.fft(p)
Y = np.fft.fft(rx_block) 
H = Y / (X + 1e-8)
h = np.fft.ifft(H)

mag = np.abs(h)


peaks, _ = find_peaks(mag)
idx = peaks[np.argsort(mag[peaks])[-2:]] #top two peaks
#print(peaks)

#circular covolution
gap = min(abs(idx[1] - idx[0]), len(h) - abs(idx[1] - idx[0]))

extra_path = 343.0 * gap / fs
wall_distance = extra_path / 2.0

print(wall_distance)
#graph
t = np.arange(len(mag)) / fs

plt.figure(figsize=(10,4))
plt.plot(mag)
plt.xlabel("Time (s)")
plt.ylabel("Magnitude")
plt.title("Channel Impulse Response (CIR)")
plt.grid(True)
plt.show()