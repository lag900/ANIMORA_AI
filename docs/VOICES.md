# Voices: options, licences, honest status
Researched 2026-11-28 from the linked pages. Licence text on a model card is not a legal opinion; training-data provenance is a separate question.

| Option | Egyptian? | Licence (source) | Commercial | Size / hardware | Status here |
|---|---|---|---|---|---|
| Piper ar_JO kareem | No (Jordanian) | per-dataset, card says "See URL" | unverified | ~60 MB, CPU | CPU-tested, ASR sim 0.968 (1 sentence) |
| Piper en_US lessac | n/a | Blizzard 2013 licence (URL in card) | unverified, read before shipping | ~60 MB, CPU | CPU-tested |
| XTTS-v2 | not listed | CPML, non-commercial incl. outputs (huggingface.co/coqui/XTTS-v2 LICENSE.txt) | NO | ~2 GB | not used |
| MMS-TTS ara | generic Arabic | CC-BY-NC-4.0 (huggingface.co/facebook/mms-tts-ara) | NO | 145 MB | not used |
| Habibi-TTS (F5 Arabic dialects) | yes (dialects) | CC-BY-NC-SA-4.0 (mirror card) | NO | n/a | not used |
| F5-TTS base | no | code MIT, weights CC-BY-NC | NO | | not used |
| Fish Speech | no | community/research; commercial needs separate licence | NO unless licensed | | not used |
| NAMAA-Egyptian-TTS (Chatterbox fine-tune, 0.5B) | yes (claims) | MIT on card | card says yes; training data not stated | 0.5B params, GPU likely fits 6 GB, unmeasured | NOT downloaded, NOT run |
| AliAbdallah/egyptian-arabic-tts-chatterbox (567M) | yes (claims) | Apache-2.0 on card; 120 h data, source not stated; training only 73% of 1 epoch | same caveat | same | NOT downloaded, NOT run |
| Chatterbox base | no Egyptian natively | MIT; repo now archived, no support; PerTh watermark in outputs | yes | 567M multilingual; Turbo 350M and Nano 110M are English | NOT run |
| OpenVoice V2 (tone-colour conversion) | not Egyptian TTS; converts timbre of any TTS | MIT | yes | small | NOT run |
| RVC (train per speaker on consented recordings, <=10 min claimed) | converts any TTS to a speaker | MIT code | yes if the speaker consents commercially | trains on GPU | NOT run |
| WORLD pitch/formant (pyworld) | no | permissive (not re-verified) | yes | CPU | CPU-tested, timbre only |

## Recommended path (not yet validated)
1. Egyptian base voice: try one of the two Chatterbox Egyptian fine-tunes (~2 GB each, needs his approval to download). Judge by ear and by Whisper round trip with an Egyptian speaker listening. Ask the authors where the training data came from before any commercial release.
2. Many distinct voices: record consenting Egyptian speakers (old man, girl, etc.), train RVC or use Chatterbox reference audio per speaker. Each needs a signed release stored under the registry's consent record (scope, commercial flag, file hash).
3. Fallback with no recordings: pyworld presets (old_man, big_man, young_girl, little_girl). They change pitch/formants of one voice and sound processed. They do not create Egyptian speech.

## Registry
`animora.voices.VoiceRegistry`: per-character voice id; engines come from voice_engines.json with source URLs; in commercial mode non-commercial or unverified engines are refused; cloning/fine-tuned voices need a Consent record (speaker, date, scope, commercial flag, evidence file + SHA-256, revocable); a voice labelled ar-EG is refused unless the engine is flagged Egyptian.

## Honest note on "Disney-level"
Disney-level acting needs trained voice actors, direction and long iteration. Local open models give usable but flat character voices. Expect a long road.
