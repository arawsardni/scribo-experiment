import torch
from pyannote.audio import Pipeline
import torchaudio

pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")
waveform, sample_rate = torchaudio.load("data/audio/(Jalin-AFO) 32.33-Meeting-ID.wav", num_frames=16000*10)
audio_dict = {"waveform": waveform, "sample_rate": sample_rate}
output = pipeline(audio_dict)
print(type(output))
print(dir(output))
