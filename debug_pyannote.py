from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import DiarizationErrorRate

reference = load_rttm('data/transcripts/GT 32.33 (Cleaned).rttm')
hypothesis = load_rttm('results/whisperx/hypothesis_(Jalin-AFO) 32.33-Meeting-ID.rttm')

print("Ref keys:", list(reference.keys()))
print("Hyp keys:", list(hypothesis.keys()))

ref = list(reference.values())[0]
hyp = list(hypothesis.values())[0]

print("Ref len:", len(ref))
print("Hyp len:", len(hyp))

ref.uri = 'test'
hyp.uri = 'test'

metric = DiarizationErrorRate()
der = metric(ref, hyp, uem=None)
print('DER:', der)
