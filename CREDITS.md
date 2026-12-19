# Credits

livecap is free software under the GNU General Public License, version 3 or
(at your option) any later version. See LICENSE. If you use or build on it,
keep this file: most of what makes livecap work was written by the people
below.

## Code livecap is built on

| Project | What it does here | Licence |
|---|---|---|
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) (k2-fsa) | Speech recognition, voice activity detection, speech synthesis | Apache-2.0 |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) (Microsoft) | Runs the speech models, through sherpa-onnx | MIT |
| [CTranslate2](https://github.com/OpenNMT/CTranslate2) (OpenNMT), via [ct2rs](https://github.com/jkawamoto/ctranslate2-rs) | Runs the Opus-MT translation models | MIT |
| [llama.cpp](https://github.com/ggml-org/llama.cpp), via [llama-cpp-2](https://github.com/utilityai/llama-cpp-rs) | Runs TranslateGemma | MIT, MIT or Apache-2.0 |
| [egui and eframe](https://github.com/emilk/egui) | The window | MIT or Apache-2.0 |
| [eSpeak NG](https://github.com/espeak-ng/espeak-ng), via [espeak-rs-sys](https://github.com/thewh1teagle/piper-rs) | Pronunciation for Piper voices | GPL-3.0-or-later; the crate MIT |
| [cpal](https://github.com/RustAudio/cpal) | Microphone, system audio and playback | Apache-2.0 |

Every Rust crate livecap uses carries its own licence, listed in its
Cargo.toml; `cargo metadata` lists them all. All of them allow use in a
GPL-3.0 program.

## Models livecap downloads

The models are not part of livecap: the app downloads them from their
publishers' releases when asked, and each keeps its own licence, which applies
to you when you use it.

| Model | Made by | Licence |
|---|---|---|
| [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), speech recognition | NVIDIA, converted by k2-fsa | CC-BY-4.0 |
| [Whisper](https://github.com/openai/whisper), speech recognition | OpenAI, converted by k2-fsa ([sherpa-onnx-whisper-*](https://huggingface.co/csukuangfj/sherpa-onnx-whisper-turbo)) | MIT |
| [Silero VAD](https://github.com/snakers4/silero-vad), finding speech | Silero | MIT |
| [Opus-MT](https://github.com/Helsinki-NLP/Opus-MT) translation models | Language Technology Research Group, University of Helsinki | CC-BY-4.0 |
| [TranslateGemma](https://huggingface.co/google/translategemma-12b-it), translation | Google, quantized by mradermacher | Gemma Terms of Use |
| [Supertonic 3](https://github.com/supertone-inc/supertonic), the voice for speaking translations | Supertone, converted by k2-fsa | OpenRAIL-M |

| [Piper voices](https://huggingface.co/rhasspy/piper-voices), for speaking translations | Each voice's maker, through the Open Home Foundation's Piper project; converted by k2-fsa | Each voice's own, listed with it in data/piper-voices.toml, with where it was read |

Apple Translation and the macOS voices are part of the operating system.
macOS's licence allows its voices only for personal, non-commercial use, so
livecap offers them only to people who say that is how they use it.
