import numpy as np
import wave
import struct
import math
import os

# Create sounds directory
if not os.path.exists('sounds'):
    os.makedirs('sounds')

SAMPLE_RATE = 44100

def save_wave(filename, samples):
    # Ensure samples are 16-bit integers
    samples = np.int16(samples * 32767)
    with wave.open(f'sounds/{filename}.wav', 'w') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        for s in samples:
            f.writeframes(struct.pack('h', int(s)))

def generate_noise(duration):
    return np.random.uniform(-1, 1, int(SAMPLE_RATE * duration))

def generate_sine(freq, duration):
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    return np.sin(2 * np.pi * freq * t)

def envelope(samples, attack_time, decay_time):
    num_samples = len(samples)
    attack_samples = int(attack_time * SAMPLE_RATE)
    decay_samples = int(decay_time * SAMPLE_RATE)
    if attack_samples + decay_samples > num_samples:
        decay_samples = num_samples - attack_samples
    
    env = np.ones(num_samples)
    env[:attack_samples] = np.linspace(0, 1, attack_samples)
    env[-decay_samples:] = np.linspace(1, 0, decay_samples)
    return samples * env

# 1. Kick: Low sine wave with pitch drop
def make_kick():
    duration = 0.5
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    # Frequency sweep from 150Hz to 10Hz
    freq_sweep = np.linspace(150, 10, len(t))
    signal = np.sin(2 * np.pi * freq_sweep * t)
    # Amplitude envelope
    signal = envelope(signal, 0.01, 0.49)
    save_wave('kick', signal)

# 2. Snare: Noise + Sine
def make_snare():
    duration = 0.25
    noise = generate_noise(duration)
    tone = generate_sine(250, duration)
    signal = (noise * 0.8) + (tone * 0.2)
    signal = envelope(signal, 0.005, 0.2)
    save_wave('snare', signal)

# 3. Hi-Hat: High pass noise (simulated by short noise)
def make_hihat():
    duration = 0.1
    signal = generate_noise(duration)
    # Crude High Pass (just differentiate)
    signal = np.diff(signal, prepend=0)
    signal = envelope(signal, 0.005, 0.09)
    save_wave('hihat', signal)

# 4. Clap: Bursts of noise
def make_clap():
    duration = 0.3
    signal = np.zeros(int(SAMPLE_RATE * duration))
    # 3 quick bursts
    for off in [0, 0.010, 0.020]:
        start = int(off * SAMPLE_RATE)
        burst_len = int(0.03 * SAMPLE_RATE)
        burst = generate_noise(0.03) * np.exp(np.linspace(0, -5, burst_len))
        end = min(start + burst_len, len(signal))
        signal[start:end] += burst[:end-start]
    # Reverb tail
    tail_len = int(0.2 * SAMPLE_RATE)
    tail = generate_noise(0.2) * np.exp(np.linspace(0, -10, tail_len)) * 0.3
    signal[int(0.05*SAMPLE_RATE):int(0.05*SAMPLE_RATE)+tail_len] += tail
    
    signal = np.clip(signal, -1, 1)
    save_wave('clap', signal)

# 5. Crash: Long noise
def make_crash():
    duration = 1.5
    signal = generate_noise(duration)
    # Very crude low fidelity crash
    signal = envelope(signal, 0.01, 1.4)
    save_wave('crash', signal)

# 6. Duck: Sawtooth waves
def make_duck():
    duration = 0.4
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    # Base freq around 400Hz
    freq = 300
    signal = 0
    # Add harmonics for "nasal" sound
    for i in range(1, 10):
        signal += (1/i) * np.sin(2 * np.pi * freq * i * t)
    
    # Amplitude modulation (quack shape)
    signal = envelope(signal, 0.05, 0.3)
    save_wave('duck', signal * 0.5)

# 7. Sad Trumpet: Wah-wah-wah-wah
def make_sad_trumpet():
    duration = 2.0
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    # Descending notes: A3 -> G#3 -> G3 -> F#3
    freqs = [220, 207, 196, 185]
    segment_len = int(len(t) / 4)
    signal = np.zeros_like(t)
    
    for i, f in enumerate(freqs):
        start = i * segment_len
        end = start + segment_len
        seg_t = t[start:end]
        # Sawtooth-ish
        seg_sig = np.sin(2 * np.pi * f * seg_t) + 0.5 * np.sin(2 * np.pi * f * 2 * seg_t)
        # Wah envelope
        env = 0.5 + 0.5 * np.sin(2 * np.pi * 5 * seg_t) 
        signal[start:end] = seg_sig * env * np.linspace(1, 0.5, len(seg_t))
        
    save_wave('sad_trumpet', signal * 0.5)

# 8. Crickets: Striped chirps
def make_crickets():
    duration = 1.0
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    # Carrier 4kHz
    carrier = np.sin(2 * np.pi * 4000 * t)
    # Modulator (chirp pulses)
    mod = (np.sin(2 * np.pi * 30 * t) > 0).astype(float) * (np.sin(2 * np.pi * 3 * t) > 0).astype(float)
    signal = carrier * mod
    save_wave('crickets', signal * 0.3)

# 9. Hooray: Major Chord Arpeggio
def make_hooray():
    duration = 1.0
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    # C Major: C4, E4, G4, C5
    freqs = [261.63, 329.63, 392.00, 523.25]
    signal = np.zeros_like(t)
    for f in freqs:
        signal += np.sin(2 * np.pi * f * t)
    signal = envelope(signal, 0.05, 0.9)
    save_wave('hooray', signal * 0.25)

# 10. Goat Scream: Frequency Modulated chaos
def make_goat():
    duration = 1.2
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    # Base freq ~400Hz with heavy vibrato (tremolo)
    vibrato = 1 + 0.2 * np.sin(2 * np.pi * 15 * t) # fast vibrato
    freq = 400 * np.linspace(1.0, 0.8, len(t)) # pitch slide down
    signal = np.sin(2 * np.pi * freq * t * vibrato)
    # Add roughness
    signal += 0.5 * np.random.uniform(-1, 1, len(t))
    signal = envelope(signal, 0.1, 1.0)
    save_wave('goat', signal * 0.4)

if __name__ == "__main__":
    print("Generating sounds...")
    make_kick()
    make_snare()
    make_hihat()
    make_clap()
    make_crash()
    make_duck()
    make_sad_trumpet()
    make_crickets()
    make_hooray()
    make_goat()
    print("Done!")
