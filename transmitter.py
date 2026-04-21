#CMPEN 462 MINI PROJECT
#Jaime Lagunas, Anon Tongngam

#transmitter.py
# This code transmits a white gaussian noise as a preamble. With a random seed fixed.
#

import numpy as np
import sounddevice as sd



######################################################## CONSTANTS ################################################################
# Constants set for the noise generation    | 
# ──────────────────────────────────────────
SAMPLE_RATE   = 48000    # Hz
PREAMBLE_LEN  = 4096     # Number of samples (length of one preamble block)
NUM_REPEATS   = 20       # Amount of time we repeat the preamble
AMPLITUDE     = 0.8      # Volume

######################################################## PREAMBLE GENERATION ######################################################
# White Gaussian noise is a good preamble because it has  |
# energy at all frequencies.                              |
# Estimation is more reliable across the full bandwidth.  |
# ────────────────────────────────────────────────────────
np.random.seed(67)
preamble = np.random.randn(PREAMBLE_LEN)

# Normalize preamble so the peak is the amplitude.
preamble = preamble / np.max(np.abs(preamble)) * AMPLITUDE

######################################################## SIGNAL TRANSMITTION ######################################################           
# Repeat preamble back to back                       |
# Processor can grab the signal cleanly and perform  |
# convolution                                        |
# ───────────────────────────────────────────────────
tx_signal = np.tile(preamble, NUM_REPEATS)

######################################################## PLAY SOUND ###############################################################
# Use sound device library to play from speakers              |
# Print statements to help user                               |
# ────────────────────────────────────────────────────────────────────────
duration_sec = len(tx_signal) / SAMPLE_RATE
print(f"Playing preamble ({NUM_REPEATS}x times, aka {duration_sec:.1f} seconds)...")

sd.play(tx_signal, samplerate=SAMPLE_RATE)
sd.wait()  

print("Done. Sound has been played. Can stop recording now")