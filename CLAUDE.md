# livecap

On-device live captions and translation of system audio or a microphone, in
Rust, for macOS (Apple silicon) and Windows. It replaces Transcrybe, a paid
closed-source Mac app. Latency matters most, then translation quality.
Everything runs offline once models are downloaded.

## How we work

- **Rust only, with invariants in the types.** Model files are only reachable
  through values made by checking that they exist, captions are never empty,
  and 16 kHz audio only comes from the conditioner. Prefer a type that cannot
  hold a bad value over a runtime check. No Python prototypes. The one Python
  file, `tools/publish_opus_mt.py`, wraps CTranslate2's converter, which is
  Python-only, and only the maintainer runs it.
- **No Docker.** The app needs native audio APIs.
- **Stacked PRs** with the `gh stack` extension (`gh extension install
  github/gh-stack`), on `main`. The first stack (pipeline, window,
  settings, installers, debug recordings, Speak for me and the voice
  catalog) is merged, and no branch is open. Start new work on a branch
  from `main`; a change on an open stack goes on the lowest branch it
  belongs to, then `gh stack rebase` and `gh stack push` (or `gh stack
  submit`). Fixes to code already on `main` go on the lowest open branch.
- **GitHub Actions:** workflows run only on `v*` tags or by hand
  (`workflow_dispatch`), to save Actions minutes. Never add `push` or
  `pull_request` triggers. Builds and installers are made locally.
- **No Claude co-author lines** in commits or PR descriptions.
- **The repository uses SHA-256 object IDs**, as does github.com/ProfDoof/livecap.
  `actions/checkout` cannot fetch it, so workflows check out with plain git.
- **Before merging**, the whole stack gets a code review to clean up odd design
  decisions.

## Building

- **macOS:** `tools/sherpa-onnx-archives.sh`, then `cargo build --release`.
  build.rs compiles the Swift files in `swift/` (Apple Translation; in the
  GUI layer, also window and menu bar helpers).
- **Windows:** run `tools\windows-env.ps1` in PowerShell, then `cargo build
  --release`. Output goes to `C:\lc` (set `CARGO_TARGET_DIR` first to change
  it), and `target` becomes a junction to it. You need these installed:
  - Visual Studio (or its Build Tools), with the "Desktop development with
    C++" workload, which includes CMake and Ninja
  - the Vulkan SDK (for llama.cpp's GPU backend)
  - NuGet (`winget install Microsoft.NuGet`), which ct2rs uses to download MKL

  Intel oneAPI is not needed: ct2rs downloads MKL and builds oneDNN itself. No
  CUDA, because the PC has an AMD Radeon RX 7900 XT with 20 GB. The script
  explains each setting; in short:
  - Everything uses the static C runtime, because CTranslate2 forces it:
    `+crt-static` in `.cargo/config.toml`, and `tools/windows-static-crt.cmake`
    for the CMake builds (oneDNN would otherwise pick `/MD`).
  - The same toolchain file forces `tools/windows-espeak-ng.h` into
    espeak-ng (Piper voices), whose bundled copy does not build with Visual
    Studio 2026 (MSVC 14.52, on GitHub's runners) otherwise.
  - Ninja, not the Visual Studio generator, which builds llama.cpp's
    vulkan-shaders-gen out of order.
  - A short target folder, because cl.exe fails on paths over 260
    characters, with `target` a junction to it, because the packager takes
    the DLLs from `target/release`. These do not work: building in the
    repository through a `subst` drive (Cargo resolves it to the long path),
    and Cargo's `build-dir` (sherpa-onnx copies its DLLs next to its build
    folder, not into `target/release`).
  - No Intel OpenMP: ct2rs 0.12 cannot link it with MSVC, so MKL runs one
    thread per translator. Opus-MT is still as fast as on the Mac (big: 50–130 ms).
- **The prebuilt sherpa-onnx libraries are pinned by SHA-256** in
  `tools/sherpa-onnx-archives.txt`. `tools/sherpa-onnx-archives.sh` (and, on
  Windows, `tools\windows-env.ps1`) puts the archive in `.sherpa-onnx/` only
  once it matches, and deletes from the build's `sherpa-onnx-prebuilt` cache
  anything it cannot check. `.cargo/config.toml` sets
  `SHERPA_ONNX_ARCHIVE_DIR` to that folder, so sherpa-onnx-sys's build script
  takes the archive from there instead of a GitHub release, and a build that
  skipped the check fails ("SHERPA_ONNX_ARCHIVE_DIR does not contain expected
  archive"). The libraries ship in the installers. Update the file with
  sherpa-onnx.
- **rustfmt:** `cargo fmt` (settings in `rustfmt.toml`: 140 columns), and
  the same for `tools/voice-catalog`; `cargo fmt --check` must pass.
- **Clippy** must pass with `cargo clippy --release --all-targets -- -D
  warnings`, on Windows and on macOS, since much of the code is per
  platform. The lints beyond Clippy's defaults are in Cargo.toml's
  `[lints.clippy]`: every `unsafe` block needs a `// SAFETY:` comment.
- **The pre-push hook** (`tools/hooks/pre-push`) runs rustfmt, Clippy and
  the tests before each push, since no workflow runs on pushes. Turn it on
  once per clone with `git config core.hooksPath tools/hooks`; skip it with
  `git push --no-verify`. It tests the working tree, so it stops while
  anything is uncommitted, and when a stack is pushed it checks only the
  checked-out branch.
- **Scanners**, also run by the hook: typos (spelling; words it must accept
  go in `_typos.toml`, with why), zizmor (the workflows), cargo-machete
  (unused dependencies) and gitleaks (secrets in unpushed commits). Their
  versions are pinned in `tools/checkers.txt`; `tools\install-checkers.ps1`
  or `tools/install-checkers.sh` installs exactly those, and the hook stops
  while one is missing or at another version. The "Checks" workflow (by
  hand or on `v*` tags) runs all of it on GitHub, with Clippy and the tests
  on macOS and Windows.
- **sherpa-onnx is linked as a shared library.** Its ONNX Runtime and ct2rs's
  SentencePiece bundle different protobuf versions, which clash when both are
  static. build.rs adds an `@executable_path` rpath for the dylibs.
- **Installers** (packaging layer): `cargo install cargo-packager --locked`,
  then:
  - macOS: `cargo packager --release --formats dmg`
  - Windows: `tools\windows-env.ps1`, then `cargo packager --release
    --formats nsis`. The installer lands in `C:\lc\packages` (through the
    `target` junction, `target\packages`).

  The Mac app is ad-hoc signed with the hardened runtime, so
  `packaging/entitlements.plist` must disable library validation and allow
  audio input.

## Models

`livecap models list | add | remove` takes these names:

- `speech`: Parakeet TDT 0.6B v3 and Silero VAD
- `whisper-turbo`, `whisper-tiny`, `-base`, `-small`, `-medium`, `-large-v3`:
  Whisper (int8, from csukuangfj/sherpa-onnx-whisper-* on Hugging Face), each
  with its own Silero VAD. `livecap run|file --recognizer whisper-turbo`, or
  Recognition in the window's settings (one choice for captions and Speak
  for me; a choice not downloaded gives way to one that is), uses one.
  Whisper is told the spoken language, so it skips Parakeet's earlier-speech
  workaround. It decodes at most 30 s, and the VAD does not cut a phrase at
  `--max-phrase-secs` (it only makes it easier to end), so longer audio goes
  to it in pieces under 29 s, each cut at the quietest moment within a
  second of an even split. Only turbo and large-v3 know Cantonese:
  sherpa-onnx ends the whole process on a language the model does not know,
  so `whisper_codes` must never offer one. On
  Windows, turbo finishes a phrase 0.4-1.3 s after it ends, against
  Parakeet's 0.1-0.5 s (8 threads save about 70 ms; DirectML is no faster).
  sherpa-onnx stops Whisper at 6 tokens a second, which cut off short
  speech; each stream raises it to 50, since Chinese, Japanese and Thai can
  take 1-3 tokens a character.
- `translategemma`: 8.4 GB
- Opus-MT models, such as `opus-mt-en-fr` (base) or `opus-mt-tc-big-en-fr` (big)

The window's Models page (Settings > Open Models…, Models… in the Mac menu
bar or the tray menu) does the same, in three tabs: Transcription,
Translation and Speech. Each row shows the licence and what it allows;
non-commercial voices show only once the user ticks "Show non-commercial
voices" (the same saved setting as "Allow non-commercial voices"). It takes
the caption window's place, with ← Back (or Esc), rather than being a window
of its own: eframe 0.38 gives AccessKit, and so screen readers, only the first
window (upstream fix not yet merged: emilk/egui#8810), and a separate Models
window was empty to them. Opening it shows the caption window if hidden.

`livecap models add --pack es,fr` adds language packs: speech recognition,
and Opus-MT between English and each language both ways (big where there is
one; into English only from the languages Parakeet hears).
The first launch offers the same, as "Get started" in the caption window,
while speech recognition is not installed.

- Opus-MT models are pre-converted (int8) at
  huggingface.co/ProfDoof101/livecap-opus-mt-ct2: 156 models, with a
  `catalog.json` giving each file's size and SHA-256. The pairs are English
  into every single language, and into English from the 25 languages Parakeet
  hears.
- `uv run tools/publish_opus_mt.py convert`, then `upload
  ProfDoof101/livecap-opus-mt-ct2`, rebuilds and republishes them.
  Conversions must run in separate processes; threads break PyTorch's model
  loading. The script's packages are locked in `tools/publish_opus_mt.py.lock`
  (`uv lock --script tools/publish_opus_mt.py` after changing them), and the
  workflow runs it with `--locked`. Its upload is a job of its own, the only
  one with `HF_TOKEN`, installing nothing but `tools/publish_opus_mt-upload.txt`
  (huggingface_hub, by hash; the file says how to rewrite it), and runs only
  from main. Calls to the Hub wait and retry on 429: anonymous requests are
  rate limited by IP address.
- When Helsinki-NLP updates models: `check <repo>` lists those new or changed
  since they were published, `convert --changed <repo>` converts only those,
  and `upload` merges them into the published catalog. `catalog.json` records
  each model's source commit, and a model counts as changed only when a file
  its conversion reads does (not its model card). The "Opus-MT models"
  workflow (by hand, a dry run unless "Convert and upload" is ticked) does
  this on Linux; uploading needs the `HF_TOKEN` repository secret.
- Some models write several languages and need a target token, such as
  `>>por<<`. The token comes from `TARGET_TOKENS` in `src/translate/opus_mt.rs`,
  and the Python script keeps a copy of that table: change both together.
- Downloads go to a staging folder, are checked against their SHA-256, and are
  only then moved into place. Stopped downloads resume with HTTP range
  requests.
- Fixed models come from Hugging Face URLs pinned to a commit
  (`resolve/<sha>/...`), never `main` or a GitHub release asset: sherpa-onnx
  replaced its Parakeet archive in place on 2026-12-14, which broke the pinned
  SHA-256. Files with no Hugging Face copy from their makers (Silero VAD, the
  Piper voices) are mirrored at
  huggingface.co/ProfDoof101/livecap-sherpa-onnx, pinned the same way.

## Debug recordings

Sessions keep their last minute of audio in memory, as recognition heard it
(mono 16 kHz), with the settled captions and translations of that stretch.
Nothing reaches the disk unless it is saved:

- the window's "Save audio" button, or "Save the Last Minute of Audio" in the
  Mac menu bar, saves into `recordings` in the local data folder;
- `livecap run|file --save-audio <folder>` saves when the session ends.

Each save is a `.wav` and a `.txt` with the captions and a `livecap file`
command that replays it with the same settings.

## Speaking translations

`livecap speak --to es --output "BlackHole"` listens to the microphone,
translates each finished phrase and speaks it into an output device. The
output is only ever a virtual microphone (BlackHole on macOS, VB-CABLE on
Windows) that a meeting app uses as its microphone; for someone in the room,
captions serve better. `--file x.wav` speaks a recording instead, for trying it.

- Voices (`--voice`): Supertonic 3 (`supertonic:N`, int8, 146 MB, OpenRAIL-M,
  31 languages, speakers 0-9, 3 diffusion steps: as clear as 5, while 2
  garbles it) and Piper voices (`piper:es_ES-davefx-medium`), one language
  each. Piper voices take IPA from espeak-ng, built from source by the
  `espeak-rs-sys` crate (bindgen, so Windows needs LLVM: `winget install
  LLVM.LLVM`). The IPA is made clause by clause, keeping the punctuation the
  voices were trained with. Each voice download carries its own
  espeak-ng-data; espeak-ng keeps global state, so `phonemes.rs` holds one
  lock.
- On macOS, the system's voices too (`apple:Carlos (Enhanced)`, listed by
  `livecap voices`), through swift/AppleSpeech.swift. AVSpeechSynthesizer
  writes into memory on its own queue, and the calling worker thread waits on
  a semaphore (its run loop has no sources, so running it only spins). macOS's
  licence allows its voices only "for your personal, non-commercial use", so
  they sit behind the same `NonCommercialUse` as non-commercial Piper voices.
- **No fixed default voice.** Until the user picks one, `speak::best_voice`
  takes the most natural installed voice for the language that is allowed
  (`VoiceChoice::preference`: macOS Premium and Enhanced, Piper by quality,
  Supertonic, basic macOS voices). Without the non-commercial setting that is
  an any-use Piper voice or Supertonic.
- **Voice licences, in the types.** `data/piper-voices.toml` lists the voices
  livecap offers. `cargo run --manifest-path tools/voice-catalog/Cargo.toml`
  rewrites it from the sherpa-onnx release (sizes, SHA-256) and each voice's
  Piper model card. A voice trained from another takes the stricter licence of
  the two: anything from the Lessac (Blizzard 2013) or Ryan (CC BY-NC-SA)
  voices is non-commercial. Voices whose licence or origin the tool cannot
  read are left out, listed at the end of the file; voices outside Piper's
  list go through `tools/voice-catalog/reviewed.toml` by hand. build.rs turns
  the list into a `static PiperVoice<AnyUse | WithRules | NonCommercial>` per
  voice, and a non-commercial voice opens only with a `NonCommercialUse`,
  made where the user says so (`--non-commercial`, or the window's "Allow
  non-commercial voices"). `src/models/licence.rs` is shared by the app,
  build.rs and the tool.
- **The voice mirror.** The voices download from
  huggingface.co/ProfDoof101/livecap-sherpa-onnx at a fixed commit
  (`MIRROR_FILES` in `src/models/catalog.rs`), not the sherpa-onnx release.
  After the list changes: `cargo run --release --manifest-path
  tools/voice-catalog/Cargo.toml -- mirror <folder>` downloads and checks
  every voice and Silero and writes the README with their licences; upload
  the folder (`hf upload ProfDoof101/livecap-sherpa-onnx <folder> .`), then
  set `MIRROR_FILES` to the new commit.
- Measured end to end into BlackHole with Apple Translation: each phrase is
  heard about 1-1.4 s after it ends. A phrase that would be heard more than
  3 s after it was translated is spoken faster (up to 1.25x at 10 s); past
  10 s it is skipped. Lateness counts the audio still queued and the wait for
  the voice. Skipping never cuts off the phrase being heard.
- In the window: Settings has a "Captions" / "Speak for
  me" choice. Speaking settings are kept apart from caption settings. The
  toolbar, the Mac menu bar and the Windows tray menu have Mute, which also
  drops what is queued; Stop finishes only the phrase being heard. A chosen
  microphone or output that is unplugged is kept and shown as not connected.
  Voice preview plays on the default output, for the user's own ears.
- `LIVECAP_SETTINGS_FILE=<path>` makes the window keep its settings in another
  file, for trying a build beside the installed app: otherwise the two
  overwrite each other's settings.

## Translation engines and defaults

Speed for one sentence into one language, on an M5 MacBook and on Windows
(Radeon RX 7900 XT; Opus-MT on the CPU, one thread):

| Engine | Mac | Windows | Quality |
|---|---|---|---|
| Opus-MT base | 30–120 ms | 30–60 ms | literal |
| Opus-MT big | 80–245 ms | 50–130 ms | much better, still literal on idioms |
| Apple Translation | 0.3–1.5 s | — | good on idioms; macOS 26+ |
| TranslateGemma 12B | 1.1–2.4 s | 0.5–1.6 s | best; handles idioms; limited by memory bandwidth on the Mac |

Parakeet adds about 400 ms after a phrase ends on either: 300 ms of silence to
end the phrase, then about 100 ms to decode. DirectML is no faster than the CPU
for it. Whisper turbo takes 0.4-1.3 s on Windows (see Models).

The defaults: Opus-MT big translates partials (speech still in progress). For
finals, the Mac uses Apple Translation and Windows uses TranslateGemma.

## Lessons learned

- **Apple Translation** deadlocks if the main thread blocks on it. On macOS
  the command line runs on a spawned thread and the main thread calls
  `dispatchMain()`.
- **Parakeet and short phrases:** Parakeet cannot be told the language, and
  under about 1.5 s of audio it often guesses English or hears nothing, more
  so in noise. Each phrase is decoded after the last 2 s of earlier speech,
  keeping only the words that start after it. On unscripted Spanish
  (CIEMPIESS) with steady noise, English captions fell from 15 to 2 with the
  same word error rate. Noise removal before recognition (GTCRN, DPDFNet) made
  word error worse in every noisy test, so it is not used.
- **Non-ASCII paths on Windows:** SentencePiece and CTranslate2 open files by
  narrow string in the ANSI code page, so Opus-MT failed in a models folder
  whose name is outside it (tested with Cyrillic, code page 1252). Opus-MT
  gets the 8.3 short path instead. sherpa-onnx and llama.cpp were fine.
- **TranslateGemma:** the llama.cpp model must be freed before exit. A leaked
  model aborts during Metal cleanup (GGML_ASSERT rsets).
- **macOS window, in the GUI layer:**
  - The app is a menu bar (accessory) app, so it can follow the user across
    Spaces.
  - A Spaces change only takes effect when the window is re-ordered
    (orderOut, then orderFrontRegardless).
  - Work other than drawing belongs in eframe's `logic()`, because `ui()` is
    skipped while the window is on another Space.
- **Checking the window on Windows:** `tools\capture-window.ps1 -ProcessId
  <pid> -Out x.png` saves the window as an image, and `CloseMainWindow()`
  closes it like its close button. `tools\ui-automation.ps1` lists the
  window's controls and presses, ticks, opens or types into them through UI
  Automation, as a screen reader would. None of these takes over the screen,
  which the person at the computer may be using.
- **Windows tray icon:** the notification area icon (`tray-icon` crate)
  stands in for the menu bar icon. A hidden window gets no frames, so a tray
  click that needs the window shows it at once, with `ShowWindow`, and the
  app acts on the click at the next frame.
- **Checking the tray without the mouse:** clicks reach tray-icon's hidden
  window (class `tray_icon_app`) as message 6002 with the mouse message in
  `lParam`. A right click opens the menu; `MN_GETHMENU` on the menu window
  gives its items, and `WM_COMMAND` with an item's ID to the tray window
  chooses it. UI Automation does not see the menu's items.
- **Windows console:** livecap is a console program, so its commands print in
  the terminal. Started from the Start menu, the window app sends its output
  to `livecap.log` in the local data folder (`%LOCALAPPDATA%\livecap\data`),
  keeping the previous launch's as `livecap.old.log`; output a parent process
  captures stays with that parent. Errors at startup are shown in a dialog on
  both platforms.
- **Data folders:** models, recordings and the log go in the local data
  folder (`src/folders.rs`), not roaming AppData, which roaming profiles copy
  to a server at sign-out. Folders left in the roaming one by earlier
  versions are moved on first use. The window's settings stay in roaming
  AppData, where eframe keeps them.
  - On Windows 11 24H2 and later, `packaging/livecap.manifest` (embedded by
    build.rs) sets `consoleAllocationPolicy` to `detached`, so Windows gives
    it no console and none flashes up.
  - Older Windows gives it a console, which it frees, so a console flashes
    briefly. Freed console handles would otherwise be reused by files opened
    later. The C runtimes inside the sherpa-onnx and ONNX Runtime DLLs keep
    the freed handles, so a line they print there could still land in a file.
- **Product decisions:**
  - (macOS) It shows on one Space by default, with a setting for every Space.
  - The window is hidden unless captions are running or settings are open.
  - The close button stops captions and hides the window; Quit is in the menu
    bar (macOS) or the tray icon's menu (Windows). A left click on the tray
    icon opens the settings.

## Open work

- Live microphone capture has not been tested on Windows (system audio has,
  through WASAPI loopback).
- Non-ASCII model folders on Windows work where 8.3 short names exist (see
  Lessons learned). On a volume without them, Opus-MT would still fail in a
  folder outside the ANSI code page.
