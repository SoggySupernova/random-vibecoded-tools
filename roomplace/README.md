# roomplace

Place a stereo recording inside a virtual room and render it binaurally (listen on headphones).

    pip install numpy scipy soundfile      # h5py only if you load SOFA HRTFs
    python roomplace.py in.wav out.wav --preset living_room --distance 2.5 --azimuth 20
    python roomplace.py in.wav out.wav --room 12,8,4 --floor wood --ceiling acoustic_tile --walls brick
    python roomplace.py in.wav out.wav --preset studio --hrtf subject.sofa --yaw 90
    python roomplace.py --list-materials / --list-presets

## How it works
1. **Early reflections** – Allen–Berkley image-source method for a shoebox room. Each image carries the
   per-octave-band reflectivity of every wall it bounced off, air absorption, and 1/r spreading.
2. **HRTF / binaural** – every reflection is filtered for its arrival direction and summed in the frequency
   domain (exact fractional delays). Built-in model: spherical-head ITD + Brown-Duda head-shadow ILD +
   simplified pinna cues. Or pass a SOFA `SimpleFreeFieldHRIR` file (nearest-neighbour lookup).
3. **Late reverb** – octave-band noise with per-band RT60 (Eyring or Sabine, from the materials, room
   volume and air absorption), level set from the room constant, interaural coherence following the
   diffuse-field sinc law, and a power-complementary cross-fade from the image sources at the mixing time.
4. **Convolution** – the stereo input is treated as two virtual speakers (`--spread` degrees either side of
   the source, or `--layout mono`); 4 speaker→ear IRs are applied with FFT overlap-add convolution.

## Caveats
* Presets are bare, empty rooms (no furniture/scattering), so RT60s run longer than real rooms.
* Absorption values are typical textbook figures; the built-in HRTF is generic, not individualised.
* Shoebox rooms only; no diffraction, no source directivity.
* Output is for headphones (no crosstalk cancellation for loudspeakers).

## Live head tracking with a phone (`--live`)
Your phone's orientation sensors act as the head tracker; the room stays fixed while you turn your head.

    pip install sounddevice            # Linux also: apt install libportaudio2
    pip install qrcode                 # optional: prints a QR code for the URL
    python roomplace.py song.wav --live --preset living_room --azimuth 30
    python roomplace.py --track-test   # check the phone + direction first, no audio

1. The program prints `https://<laptop-ip>:8443/`. Open it on the phone (same Wi-Fi) and accept the
   self-signed certificate warning (iOS needs HTTPS for motion sensors; the cert is generated and cached
   in `~/.cache/roomplace`, or pass `--cert/--key`).
2. Tap **Start sensors** (iOS asks for motion permission), put the phone on your head, tap
   **Recenter in 5 s** and look at where the speakers should be. Keys on the laptop: `r` recenter,
   `f` flip direction, `q` quit.
3. **Direction wrong (some iOS versions)?** Tap *Calibrate* on the phone and turn your head left: the sign
   is detected automatically. Or use *Invert direction* / `--flip-yaw` / `f`.
4. Phone mounting angle does not matter (the math cancels it); only the turn you do after recentering.
   Keep the screen awake (the page requests a wake lock; set Auto-Lock to Never on iOS if it sleeps).

How it works: early reflections are pre-rendered for a grid of head yaws (`--live-step`, default 3 deg),
switched with a one-block crossfade; the yaw-independent late tail uses a two-stage partitioned convolver
whose long stage runs on a worker thread. Use wired headphones: Bluetooth adds 100-200 ms and breaks the
illusion. Only yaw is tracked (no pitch/roll/head translation yet).
`--simulate out.wav [--sim-path path.csv]` runs the identical live code offline over a head-motion path.

## SOFA HRTF files (`--hrtf FILE.sofa`)
    python roomplace.py --hrtf-info P0009_FreeFieldCompMinPhase_48kHz.sofa   # what is in the file?
* Prefer the *FreeFieldComp* / *FreeFieldCompMinPhase* variants that **keep the ITD** (not `NoITD`, not `.3dti-hrtf`).
* The loader removes the bulk delay (response onset + `Data.Delay`), keeps the interaural difference with
  fractional-sample accuracy, tapers the response end, and by default matches the file's overall level to the
  built-in model's diffuse-field level so direct sound / early reflections stay balanced against the late
  tail (`--hrtf-norm none` keeps the file's own gain; compare the two if the balance sounds wrong).
* `--hrtf-info` prints sample rate, length, `Data.Delay`, onset and interaural delay ranges, how much energy
  rings on after the onset, the level correction, and warnings (e.g. a NoITD file, or measurement-room
  reflections inside the responses).

### Big rooms (church, concert hall) and the "delay between dry and wet"
An empty box has almost no reflections between the first floor/ceiling bounces and the first wall echoes, so
the image-source part of the response has a real *gap* before the diffuse tail starts. Two things make it
audible: (1) the early field being quieter than the tail (depends on the HRTF's gain), and (2) the tail
starting abruptly. Defaults now handle both:
* `--hrtf-norm scene` (default): the SOFA is scaled so this room's early field has the same energy as with the
  built-in model, so the dry/wet balance is the same whichever HRTF you use (`diffuse` / `none` are available).
* Large rooms (mixing time >= 75 ms) cross-fade over 75% of the mixing time instead of 30 ms, so the tail
  starts earlier and fills the gap. Tune with `--fade-ms` (e.g. 150-190 for a church; 30 gives the old behaviour)
  and `--reverb-db` for the overall wet level.

## Pitch (looking up/down), surround upmix, HRTF test
**Pitch** (`--live`): on the phone page tap *Calibrate pitch*, look straight ahead, and nod DOWN once and back
(or press `n`). The nod's rotation axis tells the program which way your head faces in the phone's frame, so the
phone can still be mounted any way. If up/down feel reversed, tap *Invert pitch* (`p`). Pitch rows (`--pitch-max`
45, `--pitch-step` 15) render in the background once you calibrate, so playback never waits; the nearest finished
row is used meanwhile. Roll is not tracked. `--pitch-max 0` = yaw only. `--simulate OUT --sim-path path.csv`
accepts a third pitch column.

**Surround upmix** (`--upmix surround5|surround7`, `--upmix-amount 0..1`): stereo is split per time-frequency bin
into direct and ambient parts (inter-channel coherence); the centre is extracted; ambience goes to side/rear
virtual speakers through decorrelators. The speakers sit on a circle (`--distance`) around the listener, shrunk to
fit the room. Works offline and in `--live`; cost grows with the number of speakers.

**Front/back confusion**: `--hrtf-demo OUT.wav [A.sofa B.sofa ...]` renders a blind front/back test (answer key
printed) for the built-in model and each SOFA file; pick the file you score best on. For the built-in model try
`--rear-cue 9 --front-cue 3`. Head tracking (yaw) is the strongest cue; wired headphones keep it believable.
