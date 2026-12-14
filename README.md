# faceloop

Repeatedly downscale and upscale an image sequence, on the Apple Silicon GPU.
Every decision is recorded in [SPEC.md](SPEC.md).

## The GUI

Double-click `faceloop.command` in Finder, or run:

```bash
.venv/bin/python -m faceloop gui
```

It opens `http://127.0.0.1:8765` in your browser. The page is served only to
this Mac. Close it with Ctrl-C in the Terminal window. Queued and stopped
passes are still there next time.

**From other devices on your network** (an iPad, another Mac): double-click
`faceloop-lan.command` instead, or run

```bash
.venv/bin/python -m faceloop gui --lan
```

The Terminal prints a link with an access key, e.g.
`http://192.168.1.20:8765/?key=...` (and the same with the Mac's
`name.local`). Open it once on each device; the browser remembers the key,
so the plain address works after that. The key is kept in
`state/lan_key.txt`; `--new-key` makes a new one (old links stop working).
This Mac itself never needs it.

**Updating:** after you push to GitHub, click **Update + restart** at the top
of the page (from any device). The Mac running faceloop pulls the new code,
checks that it starts, stops a running pass at its next resume point,
restarts itself, and continues the pass; the page reloads by itself. If the
pull or the check fails, nothing restarts and the error is shown. Any other
faceloop GUI running on that Mac (another port, another folder, or one left
behind) is stopped first, so nothing keeps running old code: asked to quit
cleanly like `faceloop stop`, and killed if it doesn't answer or hasn't quit
within 2 minutes (Apply patch… does the same). That Mac
needs to be able to `git pull` the repo (its branch tracking GitHub). When
there's nothing new and faceloop is already running that code, nothing
restarts: the page says so and offers **Restart anyway**, which hands back
all the memory faceloop holds. Code applied in Terminal (`git am`) after
faceloop started still restarts it, so the new code runs.

**Applying a patch:** **Apply patch…** next to it takes a patch file (from
`git format-patch`) on the Mac running faceloop: it pulls the latest code,
applies the patch with `git am` (your name and message kept), pushes it to
GitHub with that Mac's own git login, then checks and restarts as Update
does. A patch that's in already, or doesn't apply, changes nothing; nor
does anything if the folder has uncommitted changes. If the push doesn't
work, the patch stays applied and the page says how many commits aren't on
GitHub yet (push them with `git push` in Terminal). Only from the Mac
itself, not from other devices.

**Mattes tab:** double-click `mattes.command` (or run
`.venv/bin/python -m faceloop mattes`) to open the GUI straight on it; if
faceloop is running already, that just opens the tab. Pick a matte folder (e.g. `matt0.png` … `matt255.png`) and a
target parent (`a/`, `b/`, `c/` …). **Clean matte** (on by default: at or
under 8 → 0, at or over 247 → 255) removes the faint values model mattes
leave, which otherwise keep the picture hidden in the "transparent" part;
Check says how much of the matte is like that. **Check** confirms every folder has as
many frames as the matte at the matte's size (after adding or fixing
frames, **Check again** looks only at the folders that didn't match);
**Cut** (with progress: percent, time left, frames a second, the
matte frame it's on and a bar for each folder) writes
`<parent>float/255_24_a, 255_25_b …` (alpha = matte) and `<parent>face/24_a,
25_b …` (alpha = matte inverted) next to the parent (or in the **Destination**
you pick; the menu keeps the last three), the folders numbered by
creation date, oldest first, from 24 (the start and on/off are in the tab), as WebP at 95% (the default; **effort** 0 is fastest,
1 the default), lossless WebP, PNG, or **JPEG, side by side**: each frame
twice as wide, the colour on the left and the matte as grey on the right
(white = kept), for players and VJ / media-server software that take
"packed alpha" (quality 90 unless you change it). It uses every core unless Queue's
"Spare for other apps" is set.

**Convert a folder** (under Mattes, or `.venv/bin/python -m faceloop convert
<folder>`): every frame in a folder and the folders under it, to
- **side-by-side JPEG** (colour | alpha, as above; frames without alpha
  get a white right half), saved to `<folder>_sbs/` with the same folders
  inside: what `reencode_for_jps_sbs.py` did, which this replaces;
- **JPEG** with the alpha dropped (composited over black), `<folder>_jpg90/`;
- **smaller WebP** at the quality you set, the alpha kept exact, `<folder>_webp85/`.

**Compare qualities** converts the folder's middle frame at 70, 80, 90 (and
yours) and shows each with its size and what the whole folder would come
to; flip between them and the original. For pictures like these about 80 is
where most people stop seeing a difference, 85–90 is safe; gradients and
fine grain show it first, and each lossy save adds its own damage, so
convert once from the best copy. **Size** resizes the frames before they're
saved: by a percentage (1–400%), or to a width or height in pixels (each
frame keeps its shape; the middle frame's new size is shown). The scaler:
**best** (the default) is Lanczos, as sharp as a plain filter gets, with its
halos clamped off, and shrinks in linear light so fine bright detail (hair,
edges) keeps its brightness instead of greying; **sharpest faithful
shrink** is the small picture that enlarges back closest to the original
(a touch sharper, can ring a little); **smooth** is a plain area average.
With alpha the colour is weighted by it, so nothing under transparent
pixels bleeds into the edges. A size other than 100% goes in the output
folder's name (`_50pct`, `_w1280`). **full
colour detail** (JPEG) keeps colour at full resolution (4:4:4): JPEG
normally halves it, which lets the picture's colour tint the first few
columns of the matte next to the seam (up to 35 levels in red where the
subject reaches the frame's left edge) and softens saturated edges; files
are about half as big again. Frames converted already are skipped, so a
stopped run continues; the originals aren't touched; colour profiles are
kept. On the command line: `--to sbs|jpg|webp`, `-q 80`, `--size 50`,
`--full-colour`, `-o <folder>`, `--overwrite`.

**Numbering folders cut before the numbering existed:** double-click
`number-folders.command` (or run `./number-folders.command`). It asks for
the source folder (the originals), the float and face folders and the first
number (24), numbers the source's subfolders by creation date exactly as
the Mattes tab does, shows every rename (`b` → `255_24_b` in float, `24_b`
in face), lets you leave folders out, and renames only when you say y. It
writes an undo script next to itself.

**Over ssh:** `faceloop.sh` in the faceloop folder runs it as a background
service that keeps running after you log out:

```bash
cd ~/videointerleavingscaling
./faceloop.sh start
```

Easier still, make it a service once:

```bash
~/videointerleavingscaling/faceloop.sh install
```

From then on the Mac starts faceloop by itself when you log in, and starts it
again if it ever crashes. A clean quit (`stop`, or Quit on the page) stays
quit until `start`. Install also adds a `faceloop` command, so over ssh it's
just `faceloop status`, `faceloop update`, `faceloop link`, from any folder.
`./faceloop.sh uninstall` undoes it. `install --local` serves this Mac only.

- `install` / `uninstall`: the service, as above
- `start`: in the background, for other devices too; prints their link
- `status`: running or not, what it's doing, and whether it's a service
- `stop`: quits cleanly; a running pass stops at a resume point and stays queued
- `restart`: restarts in place; a running pass continues
- `update`: gets the latest code from GitHub, then restarts in place
- `log`: follows the log (Ctrl-C stops following, not faceloop)
- `link`: the links with the access key, again

**Choose…** buttons open the page's own folder browser, which shows the Mac's
folders from any device; type or paste a path at its top (Enter opens it), or
jump to Home or a drive under /Volumes. On the Mac itself it also has **Finder…**.

`./faceloop.sh start --local` serves this Mac only. Its terminal output
goes to `state/gui-terminal.txt`, cut back to its last 2 MB once it passes
8 MB (at start-up and between runs).

**Memory between runs:** 90 seconds after the last pass, quick try or
estimate finishes, with nothing running or queued, faceloop unloads its
models, drops its cached resize matrices, collects garbage and hands
PyTorch's GPU memory back to macOS (the Log says how much). Quick tries one
after another keep their models. Batches are sized on what PyTorch may use
on the GPU (the cap that leaves room for the Mac), and an AI model takes
fewer full-size frames at a time (at 812×1083, about 3 instead of 16).

**If faceloop dies:** while it runs, `state/running.json` is there; a clean
quit, restart or `launchctl stop` removes it. If it's still there at
start-up (macOS ended faceloop for lack of memory, a crash in native code,
a power cut), the Log says so on one line: when it started, the last thing
it logged, what it was preparing for the Neural Engine, and macOS's crash
or memory report from then if there is one (in
`~/Library/Logs/DiagnosticReports`). The same steps without the script:
`.venv/bin/python -m faceloop stop`, `status` and `update` (`--no-pull` just
restarts).

**Speed test:** `.venv/bin/python -m faceloop speedtest` times every scaler
(and every downloaded model) the way a pass runs it, on the GPU and the CPU,
at an 810×1080 source and a 162×216 loop size, and writes
`state/speedtest-<mac>-<date>.json`. `--only edi,xbr` limits it to some kinds
(`resize`, `xbr`, `edi`, `chroma`, `video`, `model`, `irn`, `vsr`).
`--compile` times the methods that can be fused with `torch.compile` both
plain and fused. `--engines` times the GPU against the Neural Engine for a
model of each kind at the loop size, the way a pass chooses; `--engines
--all` does it for every model you've downloaded, so you see which reach
the Neural Engine and, for those that don't, why. `--tiles` compares the GPU with the Neural Engine for a
few fast models (`--models` for others) at 162×216, 405×540, 810×1080,
1080×1440 and 1616×2160 (`--sizes` for yours): the GPU on whole frames, the
Neural Engine on whole frames converted for each size (up to a megapixel;
`--no-whole` skips it), and the Neural Engine tile by tile, converted once
at 512×512 (`--tile`), which passes use for frames over a megapixel when
it's as fast or faster. Small
frames are timed in batches, as a pass runs them. It says how far each is
from the GPU's pixels and which is fastest, writes
`state/tiles-<mac>-<date>.json`, and changes nothing a pass does. Preparing a
model for the Neural Engine the first time can take minutes (Real-ESRGAN
general: about 5); it says how long it's been every 15 s and gives up after
`--limit` seconds (300), and Ctrl-C stops it at any point. Passes prepare
models the same watched way, giving up after 10 minutes (that model and
size then stay on the GPU, remembered). A pass that meets a model or step at
a new size doesn't wait: it runs on the GPU while the Neural Engine version
is prepared in the background, and the next pass or quick try at that size
chooses (a pass never switches part way through). While one is preparing,
PyTorch's GPU cap is 3 GB lower, so the two don't run the Mac out of
memory. If faceloop dies while preparing or first loading one, that model
and size stay on the GPU from then on (not remembered as a choice), instead
of crashing there every time; the Models tab's Neural Engine section says
which, and **Try again** clears it. That section also shows how much the
converted networks take and **Clear unused** deletes the ones no pass has
loaded for 30 days (converted again if needed). `--neural` tries every tool that
isn't AI on the Neural Engine: each step, rounding included, captured as a
fixed network at a loop size and converted with Core ML in half precision,
timed against how it runs now on the same 16 frames, with the share of 8-bit
values that come out different. Resizes, xBR, DCCI, interlace, squash and
some colour resolutions convert; the pixel-art rules (bit operations),
NEDI and ICBI (picture-dependent), DPID and Super-xBR (Core ML's limits)
don't, and say why; hqx, EEDI2, NNEDI3, the codecs and ffmpeg's filters
aren't PyTorch at all. It also times the old-style colour hold, which
runs after every step. `--only resize,video,hold` picks kinds; it writes
`state/neural-<mac>-<date>.json`. For the AI models, `--engines` and `--tiles` also try
Core ML's own 8-bit quantization on the Neural Engine, next to half
precision: 8-bit weights, and 8-bit weights and maths (its ranges measured
on other frames than the timed ones); a way counts only if it's as fast as
the GPU or faster and within the same accuracy as half precision, and the
fastest such way is chosen. `--engines`, `--tiles` and `--neural` also
choose: each saves its verdict per tool to `weights/coreml/choices.json` (a
model up to a megapixel or over it; a tool shrinking, enlarging or keeping
the size), and passes then follow it at any size of that kind without
timing, checking one frame's accuracy. A size an earlier pass already chose
keeps its choice; a tool no test covered is timed by the pass as before.
The verdicts count only for the torch and Core ML versions they were made
with. `speedtest --configure` runs all three for everything, one after the
other: every model you've downloaded at the loop size, every image model
over a megapixel in tiles (at 1080×1440 and 1616×2160, or `--sizes`), and
every tool that isn't AI; the first time it can take an hour or more,
Ctrl-C stops it and what's done is kept (the report is written after each
part; `--parts 2,3` runs only those). Run it again after updating torch
or Core ML. Every one of these runs ends with a readable summary, printed
and kept next to its report (`.md`): what passes now use for each model
and tool, how much faster the Neural Engine ways are, and what stays on
the GPU and why. It ends with the outliers: models
and tools stupidly slow next to others of their kind (a model 4 times the
fastest model of its scale for the pixels it makes, a tool 10 times the
median tool at its size), ways so far off they're broken, 8-bit ways Core ML runs partly off the Neural Engine, preparations
over 2 minutes; the Build page flags those models and tools with a red
"slow" beside their step (hover for why), from
`weights/coreml/outliers.json`. An 8-bit way is chosen over half precision
only when it's clearly faster (by more than the timing's noise).
Anything over 300 ms a frame on its fastest way, timed twice so it isn't
a one-off, is pulled at that size and bigger: the test says so and
doesn't try bigger sizes (nor sizes estimated far over, time growing with
the pixels), and the Build page puts a red "slow" on a step that would
run it there, with the time it took (or the estimate from the nearest timed
size) on hover, from `weights/coreml/frametimes.json`. It's only a
warning: the step still runs. A
model the GPU can't fit at a size (out of memory) isn't tried bigger, and
the run goes on.
`speedtest --summary` makes one for the newest report
(or `--summary state/<report>.json` for another, older ones included). On the Mac GPU, ICBI, NEDI, xBR, Super-xBR, the 2xSaI
family and DPID are fused automatically (2x to 25x faster); the first
frames at each new size wait a little for compiling. `FACELOOP_COMPILE=0`
in front of the command turns that off, `=1` fuses everything fusable.

- Anyone with the link can run and delete passes: use it on a network you
  trust (it's plain http, not encrypted).
- From another device, type folder paths: Choose… and Finder would open
  windows on the Mac running faceloop. The page's own notifications need the
  page on this Mac (browsers only allow them on localhost or https); the Mac
  itself posts one when a pass ends either way (Queue tab: "When a pass ends").
- macOS may ask once whether Python may accept incoming connections: allow it.

- **Build:** choose the source and output folders, then build the pass:
  - lead-in steps (once, down to the loop size)
  - one or more cycles of steps (each step is a method plus a size; a
    cycle with no steps hands the frames on as they are, e.g. to space out
    another cycle in the pattern)
  - the pattern (e.g. `A - B`, or runs like `25A - 3B - 34A - B - 12C`), the number of cycles, and how often to save
  - the finish (a copy at each save, landed on the source size or left where it ends)
  - pass settings: rounding, how plain resizes blend, and holding the
    colours steady

  Every step shows the size it produces and where it runs: GPU or CPU, and
  for AI steps the Neural Engine where an earlier run timed it faster
  (hover for why), and the folder name updates as you
  go. "turn / mirror" is a step kind of its own (turn 90° either way or
  180°, mirror left-right or top-bottom, or turn by any angle); a part
  that ends turned is turned back automatically. A turn by any other angle
  than a quarter (`{"op": "rotate", "angle": 22.5}`, -359.99 to 359.99,
  `"resample"` `bicubic` by default, `bilinear` or `nearest`) resamples
  onto a frame big enough for the whole turned picture, its edge colour
  carried on into the corners, and at the part's end is turned back and
  cut to the size it was (in proportion, if a model enlarged it in
  between). There and back with bicubic softens a little: about a third
  of a level on average on a real picture. So a cut and stretch, gaps,
  interlace or a codec after it work along slanted lines, and the colour
  hold's reference turns the same way. No step that sets a size can come
  after it in the same part (it would size the bigger turned frame); the
  angle can ramp, so the frames turn a little further each cycle. Steps that run on turned or mirrored frames get a ↻
  line saying whether they work differently that way round, and the turn
  itself lists which steps after it do. Measured: the plain resize filters
  (except Nearest skipping pixels, and the wavelets), MMPX, Scale2x/3x,
  2xSaI, hqx, xBR, GIF, 16-bit colour, 4:2:0 and 4:1:0 are the same; the
  edge methods, Super Eagle, Super xBR, ScaleFX, JPEG, the video codecs and
  the AI nets aren't; 4:2:2, 4:1:1, squash and Super 2xSaI only differ on a
  quarter turn, interlace fields on a quarter turn or a top-bottom flip. Save and load your own presets. Under them, Build says
  whether the recipe on the page is already saved as one ("✓ Saved as the
  preset …", or "Changed since loading the preset …"); a recipe counts as
  saved when its steps and settings match, whatever its name, cycle count
  and saves. "Save as new preset…" only ever makes a new one (a name
  that's taken is refused, and saving a second copy of a recipe asks
  first); Results' "Save as preset" works the same way. **Manage…** lists
  them all to load, rename, delete, or replace one with the recipe in
  Build, the only way a preset changes (it asks, naming both). Each one
  says which other preset is closest ("same recipe as …" when only cycles
  or saves differ), and Compare lists what differs, step by step. A
  preset's name is its recipe's name, so a pass run from it is called
  after it (`<source>/<name>_…` and the saved loops `<source>_<name>_c0025`);
  saving, replacing or renaming a preset sets it. **Recent** lists finished passes
  (from `catalog.csv`, newest first), and Load puts that exact recipe back
  in Build; **From a folder…** does the same for a finished pass anywhere:
  pick its folder, one of its saved loops, or a loop exported from it. "Estimate & queue…" times one batch on
  the GPU, shows hours and disk space, and asks before adding the pass to
  the queue. nnedi3 and EEDI2 get slower as a loop adds detail (nnedi3
  best: 22 ms per frame in the first cycle, 81 by cycle 11), so with those
  in the cycles the estimate also runs a few frames on through the loop
  (up to 60 cycles, about half a minute) and uses the average over the pass.
  - **Disk space:** besides the saved loops, a pass needs room while it
    runs for the frames at the last save point, where the next cycles start
    (in the pass folder's `.work/`, deleted at the end). They're kept
    uncompressed, every frame at the loop size, once, so they can be far
    bigger than the saved loops: 2,000 frames at 3840×2160 come to about
    46 GB. Saved as PNG with nothing in the finish and no landing, nothing
    is kept: the saved loop holds those frames exactly, so the next cycles
    start from it. "This pass" in Build shows the figure and what's free on
    the output folder's drive as soon as both folders are chosen (in red
    when it won't fit); the estimate adds the saved loops and the passes
    already queued on that drive, and the Queue tab totals what's still to
    run, per drive. A pass without room stops at the start and says what
    helps: fewer frames per pass, a smaller loop size, or an output folder
    on a drive with more space.
  - **Longer runs:** the same recipe with more cycles goes to the same pass
    folder and continues it. An unfinished pass picks up where it stopped. A
    finished one continues from its last saved loop when that holds the
    frames exactly (PNG, nothing in the finish, no landing): faceloop leaves
    a hidden `.faceloop.json` in such loops to know it. Otherwise it runs
    again from the source, and the saved loops it already has come out the
    same. The Build tab says which, and the estimate counts only the new
    cycles.
  - **Quick try** runs the recipe on a few consecutive frames for a number
    of cycles right there (nothing queued; it shares the GPU with a running
    pass) and shows the frames; click one for the viewer. With a chain (below)
    a menu beside it sets how far down the chain it goes: each pass runs on
    the try's frames from the pass before, to the cycle the next one takes
    over at; the last one tried runs the cycles set there (at most its own),
    and the box then says so ("cycles of the last one (grain)").
    It shows a row of frames per pass, and the viewer has every pass's saves.
  - **Chain: more passes after this one**: more passes, each run on a saved
    loop of the pass before it, added like steps (↑ ↓, on / off, ⧉, ✕):
    a preset, "the recipe above, again", or a copy of the recipe on Build
    as it is now (kept as it was when added, so you can go on changing
    Build). Not the same as + cycle from a preset, which runs a preset
    inside this pass. Each takes the last save of the
    pass before it, or a cycle you choose. Estimate & queue adds this pass
    and then each of them, linked: in the queue each one says whose output it
    runs on, waits until that pass is done, then takes its saved loop as its
    source (named after it, as "Load as input" does). If that pass stops or
    fails, the rest wait: Continue it and they go on. Each is a pass of its
    own (its own lead-in, loop size, finish, settings and results); the
    presets are read when you queue. The chain is kept with the page.
    - With a chain set, the button says what it adds (**Estimate & queue +
      2 passes…**), and loading another recipe (a preset, Recent, Results'
      "Load its recipe", JSON) asks whether to keep the chain or clear it
      (Undo brings a cleared one back).
    - **stop it there**, beside a chosen cycle: the pass before stops once
      it has saved that cycle, and this one starts at once, instead of
      waiting for all its cycles. The queue says so on its row; Continue
      runs the rest of it later.
    - **Save chain…** keeps the chain under a name (in `presets/chains/`);
      Load puts a saved one in place of the chain on Build, after whatever
      recipe is there (Undo puts the old one back), Delete… removes one.
    - The saved loop each pass hands over at is written losslessly (WebP
      lossless, whatever the recipe's format), so a link adds no
      compression of its own; the other saves are as the recipe says. (If
      the pass had saved that cycle before, as a run with its recipe
      already there, that save is kept as it is.) Quick try down the chain
      hands over losslessly too.
    - Estimate & queue times every pass of the chain: each later one on the
      source's frames scaled to the size the pass before it saves at (its
      own frames don't exist yet), cut short where a pass stops at the
      handoff, and shows each and the whole chain's time and disk. Each
      queued pass keeps its own estimate.
  - **+ cycle from a preset** adds a cycle that runs a whole preset: its
    lead-in (from the frames as they come), as many of its cycles as you set
    (at least one round of its pattern; its own cycles total to start
    with), then its finish and landing. It hands the frames on wherever that
    ends, and counts as one cycle toward the cycles total and the saves.
    "Every time" runs it whenever the pattern gets to it; "once only" just
    the first time (after that it hands the frames on as they are). The
    preset is copied into the recipe (changing the preset later doesn't
    change it); the colour hold and the other settings for a whole pass are
    this pass's, and the cycle says when the preset was saved with others.
  - **on / off** on each step turns it off to try the recipe without it: the
    step stays (greyed, and kept in presets) but doesn't run, and the code,
    folder name, sizes and estimates are those of the recipe without it.
    Click again to turn it back on.
  - ⧉ duplicates a step, "duplicate" a cycle; ↶ ↷ (or ⌘Z / ⇧⌘Z) undo and
    redo; **JSON** shows the recipe as text to copy, or takes one pasted in.
  - The page keeps itself: the recipe being edited, the open tab, the quick
    try's settings and its last try are saved on the Mac as you go
    (`state/session.json`), so closing the page, restarting faceloop or
    opening it from another device picks up where you left off.
- **Queue:** passes run one after another, with progress, time left, the
  clock time it should be done and where the last cycle's time went. The
  running pass shows its latest saved frame (View saves opens the viewer).
  The browser can notify you when a pass ends (it asks the first time you
  queue one), and the tab title shows the progress.
  - A chain's passes are shown together, under a line naming them with
    their states and estimates, with **Stop the chain** (stops the pass
    running; the rest wait) and **Remove the chain** (every pass of it not
    running; Undo puts them back).
  - "Spare for other apps" (none / 10% / 25%) keeps the Mac responsive while a
    pass runs, by idling the GPU in short gaps and using fewer CPU threads.
    The output doesn't change, only the speed.
  - faceloop always leaves 4 GB of memory free, so the Mac doesn't start
    swapping.
  - Passes run save point to save point: a batch of frames goes through
    every cycle up to the next save point on the GPU and is saved there,
    then the next batch, so the progress reads "cycles 25–48 of 200: 800 of
    2,000 frames", and a saved loop is complete once every frame is in it,
    before the next cycles start. Only the frames at the last save point are
    kept in between (see Disk space).
  - Each stretch's log line says where its time went (read, steps, finish,
    saves); a long one also logs how far it's got every ten minutes.
  - Pause/Resume holds without losing anything; Stop ends after the current
    step and Continue picks up from the last batch that was saved.
  - **Stop after next save** lets the running stretch finish, writes that
    saved loop (all its frames), then stops: for when the loop you have is
    enough. It ends as stopped, not done, so Continue still runs the rest
    from there; click it again before then to let the pass run on. Asked
    during the last stretch, the pass simply finishes.
  - **When a pass ends** (done, failed or stopped), the Mac running faceloop
    posts a notification, with a sound (a different one if it failed or
    stopped), even with no page open. Both can be turned off there; Test
    shows one. The first may ask to allow notifications from Script Editor
    (System Settings → Notifications).
  - Remove takes a job off the queue straight away; **Undo** at the bottom of
    the page puts it back where it was (its files are never touched).
- **Results:** every pass in an output folder, filterable and sortable
  (newest, oldest, name, starred, or **chains together**: each pass under
  the one it ran on, indented). Each card shows its progression sheet
  (below), any step-by-step sheets and the last saved frame as thumbnails
  (click for full size).
  - The card is titled by the pass's name and code. "made from" shows the
    chain it came through (source → pass (cycle) → this); click a pass to
    jump to its card. Its steps are listed one part per line (lead-in, each
    cycle, finish), and the folder is folded away under "folder".
  - **Export…** copies one saved loop out under a name of your choosing
    (suggested from the chain: `BG_faceSource_soft-c200_grain_c100`) into a
    folder you pick (remembered): the frames as they are, or renamed to
    `<name>_0001.webp` ..., plus `faceloop.json` saying what made it (the
    recipe, its code, the chain, and the original frame names). It never
    writes over a folder that already has files.
  - **View** opens the viewer: frames with ← →, saved loops with ↑ ↓,
    playback at any fps (space), and a comparison with another loop or
    another pass, side by side or with a wipe that follows the mouse (W);
    the one compared with (the source, for a quick try) is on the left.
  - ☆ stars a pass, "+ note" adds a note (both kept in the pass folder's
    `notes.json` and searchable), "Disk size" shows its disk use, Finder shows
    it in the Finder.
  - **Delete…** asks what to remove: just the saved frames, keeping the
    recipe, notes, log, drift readings, contact sheets and 4 example frames
    from the last saved loop (in `examples/`), so the card stays with "frames
    removed" and Load its recipe still works; or everything, with its
    catalog row (kept in the folder as `catalog_row.json`, so Put Back
    brings the pass back whole).
  - Where deleted things go is a setting at the top of Results, used for
    passes, models and presets alike: **moves to the Trash** (the default;
    the space comes back when the Trash is emptied) or **deletes straight
    away** (space back at once, nothing to put back).
  - **Redo sheets** makes a pass's contact sheets again with the current
    layout, from the captures it keeps (`.contact/`): for passes made before
    the zoom below.
  - "Load its recipe" puts its recipe (steps and settings) on the Build
    tab, ready to tweak; "Save as preset" keeps the recipe as a preset.
    A pass whose recipe is already a preset shows "✓ preset …" there
    instead, as does its line in Build's Recent list.
  - "Load as input" makes one of its saved loops (c25, c200, ...; the latest
    is picked first) the Build tab's source, so passes chain; the last
    choice, "the frames it was made from", is the pass's own source. It
    leaves the recipe alone, so that plus "Load its recipe" sets up the
    same pass again.
- **Models:** every model with its size on disk: download (with
  progress), delete, or a link where weights are fetched by hand. Below it,
  which engine (Neural Engine or the GPU) each model got for each frame size,
  with "Test again" and "Clear all".
- If faceloop stops answering, a red banner says so until it's back.
- **Log:** everything in one place: each pass's log lines and recipe,
  estimates with their timings, full errors, and anything printed in the
  terminal, kept in `state/log.txt`. "Copy latest" copies this Mac's setup
  plus everything since the last pass or estimate started, ready to paste
  when asking for help; "only errors and warnings" filters it.
  - A chained pass is filed under where it came from, named by the passes
    it came through: the source, then each pass's name and the cycle taken,
    e.g. `BG_faceSource+soft200+grain100/...` (`+grain2-100` when a name ends
    in a digit; a pass with no name gives its code). Its saved loops carry
    the same chain (`BG_faceSource+soft200_grain_c0100`), and Queue, Results
    and Build show it as `BG_faceSource → soft (c200) → grain (c100)`. If
    another pass already went there under the same name (two recipes both
    called soft, or a preset replaced since), the code is added for the new
    one (`+soft-8ba5c200`), so two sources never share a folder. A very long
    chain keeps its source and its last passes (`BG_faceSource+…+grain100`).
    Its contact sheets use the same frames as the original source. (Chained
    passes from before this were named by codes, `BG_faceSource+8ba5c0200`;
    running them again starts under the new name.)
  - A chain hands each pass the saved loop of the one before, written
    losslessly for it (see Chain, above), so the links add nothing of their
    own; "Load as input" by hand takes a saved loop as it is.

**Progression sheet:** every pass makes `contact/progress.webp`: a few
sample frames spread evenly through the sequence (rows: 3 by default, 2-5
set at the top of Results, "Sheets"), as the source has them and then as
each saved loop has them (columns: c25, c50, ...; with more than 40 saves,
40 of them evenly spaced, the first and the latest always in). It's drawn
again at every save, from small copies of those frames kept in
`.contact/saves/` as each save is written.

**Step-by-step sheets** (off unless "step-by-step sheets too" is ticked at
the top of Results, or `faceloop run --step-sheets`; they cost time and
disk): each saved loop has a sheet per cycle
(`contact/c0025_A.webp`, ...; older passes `.png`, or `contact_A.png`). Rows are the
same randomly chosen frames for every pass of a source; columns are the
cycle's start and every step. Each frame has two rows: the whole frame,
shrunk to fit, and a **zoom** on its most detailed spot (where it has the
most edges: eyes, hair, texture), at real pixels: a 320-pixel square of the
biggest step's frame at 1:1 (when every step is small, enlarged a whole
number of times, marked x2, x5 ...), and the same spot of every smaller step
enlarged with nearest to match, its scale in the corner, so its pixels show
as blocks. When a cycle converts colours or turns the frames, the last
column, "back (automatic)", shows what it hands on: converted back and
turned upright again, as the next cycle gets them; Build shows the same as
a ↺ row after the cycle's last step. Click a sheet to see it full size.

The Terminal commands below still work; recipes are the same JSON the GUI
saves as presets (in `presets/`).

## Setup (once)

Needs [Homebrew](https://brew.sh).

```bash
./setup.sh
```

or just double-click `faceloop.command`: if setup hasn't been run, it runs
it first. AI models are downloaded when you want them, checksummed: the
Models tab (one at a time, or a whole group; sizes are shown before you
download), or the Download button on a step that uses one you don't have.
`.venv/bin/python -m faceloop models fetch --all` gets every one (about 1 GB).

**Check setup** (Models tab, or `.venv/bin/python -m faceloop selftest`)
checks that Python is native arm64, that PyTorch sees the Mac GPU, that the
WebP writer can use sharp_yuv, that resizing on the GPU matches the CPU,
that Xcode's command line tools are there (EEDI2, NNEDI3 and Apple's
upscalers need them), and that every downloaded model runs. Each is ok,
warning or failed, with what to do. If the GPU isn't in use, or the last
check failed, the header shows a red "⚠ setup" until it's fixed.

**Run speed tests** (Models tab, or `.venv/bin/python -m faceloop speedtest
--configure`) times every downloaded model and tool on the GPU against the
Neural Engine, so passes start on the faster one rather than timing it on
their first frames. Run it again after downloading new models. It takes from
several minutes to an hour; queued passes wait for it.

**Frames in Desktop, Documents, Downloads or iCloud Drive:** macOS keeps
those folders private to the apps you've allowed, so faceloop started from
Terminal (or over SSH) may get "Operation not permitted" there; it says so,
and the folder browser marks them. Keep frames and output in a folder of
their own in your home folder (e.g. `~/frames`) instead.

## Try it

```bash
# how long would this pass take on all frames? (times one full batch)
.venv/bin/python -m faceloop bench examples/demo.json --source /path/to/frames

# run it on the first 20 frames only
.venv/bin/python -m faceloop run examples/demo.json --source /path/to/frames --out /path/to/runs --limit 20

# the whole folder
.venv/bin/python -m faceloop run examples/demo.json --source /path/to/frames --out /path/to/runs
```

Stopping with Ctrl-C is safe. Running the same command again skips finished
frames.

## Recipes

A recipe is a JSON file with three parts:

- **lead-in:** runs once, from the source down to the loop size.
- **cycles:** alternate in `pattern` order, starting at the loop size. Each
  cycle continues from wherever the previous one ended. `iterations` counts
  single cycles. The pattern is a list of cycle names, one per cycle, run in
  order and repeated until `iterations`; a recipe file may also write it as
  runs, a count before a cycle's name: `"pattern": "25A - 3B - 34A - B - 12C"`
  is A 25 times, B 3 times, A 34 times, B once, C 12 times (75 cycles a
  round). Saved recipes keep the list; the Build page shows and takes runs.
- **finish:** at every save point, a copy goes through the finish steps and
  is saved, back at the source size or (if you choose) at whatever size the
  finish ends.

```json
{
  "name": "demo",
  "lead_in": [
    {"op": "resize", "method": "area", "width": 162}
  ],
  "cycles": {
    "A": [
      {"op": "resize", "method": "nearest", "width": 54},
      {"op": "model",  "model": "w2x-cunet-n1"},
      {"op": "resize", "method": "area", "width": 108},
      {"op": "model",  "model": "realesr-animevideov3"},
      {"op": "resize", "method": "area", "width": "loop"}
    ],
    "B": [
      {"op": "resize", "method": "bicubic", "width": 81, "antialias": false},
      {"op": "model",  "model": "rcugan-x2"},
      {"op": "resize", "method": "area", "width": "loop"}
    ]
  },
  "pattern": ["A", "B"],
  "iterations": 200,
  "save_every": 25,
  "finish": [
    {"op": "resize", "method": "bicubic", "width": "source"}
  ]
}
```

- `method`: `nearest`, `area`, `bilinear`, `bicubic` (= Catmull-Rom),
  `lanczos` (3 lobes) and `lanczos2`/`lanczos4`/`lanczos8`, `mitchell`,
  `bspline`, `hermite`, `gaussian` (with `"sigma"`), `magic` (Magic Kernel
  Sharp); round filters `ewa_lanczos`, `ewa_robidoux`, `ewa_robidouxsharp`;
  frequency-domain `dct`, `fft` (edges wrap around), `wavelet53`,
  `wavelet97` (JPEG 2000). `catrom`, `spline16`/`spline36`/`spline64` and
  `ewa_lanczossharp` were dropped as twins of another filter; recipes that
  name one get the twin (Catmull-Rom is Bicubic exactly, Spline16 ~ Bicubic,
  Spline36 ~ Lanczos, Spline64 ~ Lanczos 4, EWA Lanczos sharp ~ EWA Lanczos).
  - `"antialias": false`: shrink without prefiltering
  - `"fixed_point": true`: low-precision maths like old hardware scalers
  - `drop` removes pixels and copies the rest untouched, nothing averaged
    (`"keep": "first"`, the default, or `"last"` of each group). Unlike
    `nearest`, which alternates at even factors so the picture stays put,
    it keeps the same one every time, so in a loop the picture creeps:
    `first` toward the bottom-right, `last` toward the top-left, half a
    pixel per halving. Enlarging repeats
    pixels like `nearest`. `"band": N` (1-64) keeps or drops whole bands
    of N pixels instead of single ones (a halving: keep N, drop N).
    `"drop_lines": "columns"` or `"rows"` drops one way only: the width
    sets the factor and the other side keeps its size, so the picture is
    squashed until a later resize (or the landing) sizes it back. With
    `keep` that gives the four ways of a slice: columns or rows, the first
    band dropped (`last`) or kept (`first`). To cut and stretch back in
    one step, use `slice` below.
- `{"op": "xbr", "scale": 2}`: xBR pixel-art upscale (2, 3 or 4).
- `{"op": "edi", "method": "hqx", "scale": 3}`: edge-directed and pixel-art
  upscalers: `dcci`, `nedi`, `icbi`, `eedi2`, `nnedi3`, `mmpx`,
  `scale2x`, `scale3x` (×3/×9), `2xsai`, `super2xsai`, `supereagle`, `hqx`
  (×2/×3/×4), `superxbr`, `scalefx` (×3/×9); ×2/×4/×8 unless noted.
  Apple's own, on a Mac: `vt-fast` (VideoToolbox low-latency super
  resolution, ×2), `vt-best` (VideoToolbox super resolution, ×4) and
  `metalfx` (MetalFX spatial upscaling, ×2/×3/×4).
- `{"op": "vsr", "model": "basicvsr-reds4", "memory": 1}`:
  BasicVSR ×4. `memory` 1 (default) treats every frame alone; more lets it
  learn from that many neighbouring frames, in frame-number order, inside the
  batch in memory only; with it `direction` (both / forward / backward),
  `order` (normal / reverse / shuffle) and `flow` (0-3).
- `{"op": "video", "mode": "fields", "field": "alternate", "rebuild": "linear"}`:
  interlacing, keep one field (`top`, `bottom`, `alternate` per cycle) and
  rebuild the other lines (`double`, `linear`, `cubic`).
- `{"op": "video", "mode": "squash", "axis": "x", "factor": 0.75, "down": "area", "up": "bicubic"}`:
  squeeze one axis and stretch it back (anamorphic / low horizontal resolution).
- `{"op": "slice", "lines": "columns", "band": 8, "cut": 1, "of": 2, "keep": "first", "shift": 0, "stretch": "lanczos", "seams": "blend"}`
  (the Build tab's "cut & stretch"): cuts bands out and stretches what's
  left back to the size it was, in one go: one weight matrix per axis, so
  there's no in-between picture, nothing is resized or rounded twice, and
  no resize or landing is needed after it. Bands of `band` lines (1-4096)
  across (`columns`), down (`rows`) or `both`, in groups of `of` bands
  (2-64); `cut` of each group go (1 to `of` - 1): the last ones with
  `keep` `first`, the first ones with `last`. `shift` moves the band grid
  that many lines. `stretch`: `nearest`, `bilinear`, `bicubic`, `lanczos`
  (2/4/8 lobes too), `mitchell`, `bspline`, `hermite` or `magic`. `seams`
  `blend` (default) lets the filter reach across the cuts, as cutting and
  then resizing would (soft joins, some ringing); `clean` stretches each
  piece on its own (edges repeated), so the joins are hard and nothing
  bleeds across. `band`, `cut` and `shift` can ramp: a band ramped from 8
  to 1 over the run is a sweep from wide bands to single lines, and a
  ramped shift makes the cuts travel. The alpha is cut and stretched with
  the picture. The colour hold leaves this step alone (held, its colour
  would be pulled back to where things were; its weights sum to 1, so it
  adds no colour). With the source hold, the steps after it are still held
  against the uncut source, which pulls their coarse colour back toward it;
  the classic hold follows the cut.
- `{"op": "gaps", "band": 1, "cut": 1, "of": 3, "lines": "both"}` (the
  Build tab's "gaps & holes"): blanks lines of the picture, in two kinds.
  - **In place** (no `width`): the frame keeps its size. On the same band
    grid as cut & stretch, of each group of `of` bands (2-64) of `band`
    lines (1-4096), `cut` are blanked where they are (the last ones with
    `keep` `first`, the default; the first with `last`), across
    (`columns`), down (`rows`) or `both` (the default: a grid); `shift`
    moves the grid that many lines. `band`, `cut` and `shift` can ramp
    (holes that sweep from wide bands to single lines, or travel). The
    colour hold leaves it alone.
  - **Spread out** (a `width`): each pixel becomes a block with a gap of
    `gap` pixels (1-16, default 1) along its right and bottom edges (`"at":
    "start"`: left and top), `lines` `both` (a screen's pixel grid), `rows`
    (scanlines) or `columns`, and the frame grows to the width. A block
    keeps at least one pixel of its colour, so there's a gap only where a
    pixel becomes 2 or more; whatever shrinks it later takes the gaps in.
  - Either way the blank is `level` (0 black, the default, to 255 white);
    `transparent` (`true`, or how see-through as a %) makes it
    see-through, which gives the frames an alpha channel from there on
    (see `alpha` below), saved with them (PNG, or WebP with the alpha kept
    exact). `"level": "picture"` (see-through only) leaves the picture's
    own colour under it, so steps after it blend in picture rather than
    black. Steps after it move the alpha along; the ones that blend
    (smooth resizes, AI models) soften its edges, more with each cycle.
  - Recipes from before it was a step of its own load as it, with the same
    pixels, code and folder name: the resize method `gaps` (at the frame's
    own size it becomes in place with `"held": true`, the colour hold
    running after it as it did then; untick "held (as made before)" to
    leave the holes alone, which makes a new folder), and cut & stretch
    with `"fill": "holes"`.
- `{"op": "preset", "name": "soft", "recipe": {...}, "cycles": 40}` (Build's
  "+ cycle from a preset"): a whole recipe as one cycle, alone in it: its
  lead-in (its `"source"` is the pass's source; it starts from the frames
  as they come), `cycles` of its cycles in its pattern (at least one round;
  its `"loop"` is where its lead-in ends; ramps count its own cycles), then
  its finish and its landing; the frames go on from wherever that ends.
  `"once": true` runs it only the first time the pattern gets to it. The
  pass's own settings for a whole pass (colour hold, rounding, light, past
  black and white, alpha, output) are used, not the recipe's; its name and
  its own `iterations` and `save_every` don't count for the code. A preset
  can't be a cycle inside a preset cycle. On its own source, a preset cycle
  makes the same pixels as that preset run for that many cycles.
- `{"op": "resize", "method": "dpid", "width": 54, "lambda": 1.0}`: DPID,
  detail-preserving downscaling (keeps small highlights that stand out).
  `lambda` 0 = plain box filter; higher = more emphasis on standout pixels.
- `{"op": "resize", "method": "fit_bicubic", "width": 54}` (or
  `fit_lanczos`): the sharpest faithful shrink. It solves (least squares)
  for the small picture that bicubic (or Lanczos-3) enlarges back closest
  to the original: as sharp as the small size allows, exactly on the
  source's pixel grid, flat areas kept exactly. Paired with that enlarge in
  a loop, the shrink undoes the enlarge exactly, so after the first cycle
  the loop stops wearing the picture down: tested over 30 cycles of x2
  down and up, area then bicubic went from 24.7 to 20.4 dB on hard edges,
  fit_bicubic then bicubic stayed at 25.3. It can overshoot a little at hard
  edges (it takes `"antiring"`); enlarging with it is the plain filter.
- `{"op": "irn", "direction": "down", "scale": 4}`: IRN, an AI
  model trained as a matched shrink (`down`) and enlarge (`up`) pair. `"variant"`: `"standard"` (×2/×4/×8, the
  default), `"plus"` (IRN+ ×4, GAN-trained) or `"finetune"` (×2,
  JPEG-robust).
- `{"op": "chroma", "mode": "420"}`: colour resolution reduced like a video
  codec: `422`, `420`, `411` (DV), `410` (YUV9). Optional `"matrix": "709"`.
  `"up"` is how the colour comes back to full size: `"nearest"` (the
  default: each block repeats its colour, blocky colour edges), `"bilinear"`
  (blended between block centres, as players and JPEG decoders do) or
  `"cosited"` (MPEG-2 / H.264's siting: the colour samples on each block's
  first column, made with a tent filter as encoders do, blended between).
  The size doesn't change, so there's no width.
- `{"op": "colour", "mode": "negative"}`: a colour conversion. The steps after
  it work on the converted picture, and the part (lead-in, cycle, finish)
  converts it back at its end before handing the frames on (`"undo": false`
  keeps it). Modes: `negative`, `invert_luma` (brightness flipped, colour
  kept), `invert_channel` (`"channel"` r/g/b), `swap` (`"order"` bgr, rbg,
  grb, gbr, brg), `hue` (`"angle"` in degrees, its colour plane turned in
  `"space"` `ycc` (YCbCr, the default), `lab`, `oklab` or `yiq`, the
  lightness left alone), `adjust` (one channel, `"channel"` 0, 1 or 2, of a
  `"space"`: `rgb`, `ycc`, `lab`, `oklab`, `lch`, `oklch`, `hsv`, `hsl` or
  `yiq`, multiplied by `"scale"` (1.25 by default; 0.01-100, negative flips
  it) then moved by `"offset"` (-1 to 1, in the channel's 0..1 as shown
  as RGB; for a hue channel 0.25 is a quarter turn), then back to RGB),
  `yuv` / `lab` / `oklab` / `lch` / `oklch` / `hsv` / `hsl` / `yiq` (that
  colour space shown as RGB, each channel scaled to 0..1; CMY would be the
  negative), `601_as_709` / `709_as_601` (YCbCr made with one matrix and
  read with the other). The hue's `angle` and adjust's `scale` and `offset`
  can ramp; the part converts back with that cycle's own value. The colour hold leaves the
  converted steps alone and runs once after converting back. Colours pushed
  out of range (`invert_luma`, `hue`, `adjust`, the matrix swaps) are clipped, so
  those don't come back exactly. No width.
- `{"op": "compress", "format": "jpeg", "quality": 30}`: saved in a lossy
  format in memory and read back. `jpeg` (`quality` 50, `subsampling` 420),
  `webp` (`quality` 0-100, 80 by default; with faceloop's libwebp also
  its edge filter: `filter_strength` 0-100, 60 by default, 0 = off, and
  `filter_sharpness` 0 (sharpest, the default) to 7 (softest)), `gif` (`colours` 256, `palette`
  `mediancut` / `maxcoverage` / `octree`, `dither` true for
  Floyd-Steinberg, off by default: before, the dither setting was ignored
  by Pillow, so GIF steps were never dithered whatever it said), `rgb16`
  (`depth` 555 / 565, by ffmpeg's own conversion, swscale, which
  dithers with its own small ordered pattern), and 90s video codecs (need
  PyAV): `mpeg1`, `h261`, `h263`, `flv`, `rv10`, `rv20` with a `quality`;
  `cinepak`, `roq`, `svq1` with an optional `quality` (left out: the
  encoder's own default); `cinepak` also `strips` (1, 2, 3, 4, 8, 16, 32;
  fewer on frames too small for them); `msvideo1` (no settings in ffmpeg);
  `dv_pal` / `dv_ntsc` with a `deadzone` (0-1024, 7 by default: higher
  drops more fine detail); `h264` (x264, each frame on its own) with a
  `quality` and `deblock` -6 (block edges kept hard) to 6 (smoothed), 0 by
  default, or `"off"`. More real codecs, each run by its own encoder and
  decoder (ffmpeg's, through PyAV, every frame a keyframe), all with a
  `quality`: `mpeg2` (DVD), `mpeg4` (DivX / Xvid), `msmpeg4v2`,
  `msmpeg4v3` (DivX ;-) 3.11), `wmv7`, `wmv8`, `mjpeg`, `vp8`, `vp9` (libvpx)
  and `av1` (SVT-AV1, decoded by dav1d; slow). `rpza` (Apple Video "Road
  Pizza") takes a `threshold` 1-31 instead. Stills through their own
  libraries: `jpeg2000` (OpenJPEG; `ratio` 2-500, 20 by default: how many
  times smaller) and `avif` (libavif, `quality` 0-100; slow). `palette`
  maps to a fixed system palette, as an 8-bit or 4-bit screen showed
  pictures: `set` `websafe` (the default), `mac8`, `mac4`, `win16`, `win20`,
  `ega`, `cga`; mapped and dithered by ffmpeg's paletteuse, `dither` as
  ffmpeg names them: `floyd_steinberg` (the default), `bayer` (ordered;
  `bayer_scale` 0-5, 2 by default), `heckbert`, `sierra2`, `sierra2_4a`,
  `sierra3`, `burkes`, `atkinson` or `none`. `fax` scans the frame onto a fax page (1728 dots
  across; `page` 0.05-1 is how much of the page's width it fills, 0.25 by
  default), at `resolution` `standard` (98 lines per inch down) or `fine`
  (196), `mode` `photo` (dithered) or `text` (black or white at half grey), both
  by Pillow, sends it as CCITT Group 3 through libtiff and prints it back dot for dot. Fax sets
  its own size, so it takes no `at`. Any format can run at a size, the way they were
  used: `"at": {"width": 176, "height": 144, "down": "area", "up":
  "bicubic"}` fits the frames inside that box (keeping their shape), or
  `"at": {"percent": 25}` takes a share of the frame; either way they're
  compressed there and enlarged back, so the picture stays put.
  Fed back into itself every cycle, a block codec walks the picture: it
  leans each block towards the ones above and to its left. So in cycles
  the block grid moves (back and forth over every position, in a fixed
  scrambled order, in steps of two pixels where colour is at half
  resolution) and every other cycle the codec gets the frame upside down
  and gives it back turned the right way. Each pass is still the codec's
  own; over 64 cycles nothing moves more than about 0.2 px (WebP walked 3.5 px
  before, H.264 1.2). Lead-in and finish run once and aren't moved or turned.
- `{"op": "enhance", "mode": "unsharp"}`: sharpen or soften, size
  unchanged, through ffmpeg's own filters with their own settings (by
  ffmpeg's names, see ffmpeg-filters): `unsharp` (`lx`, `ly` matrix size,
  odd 3-23 and together at most 26, 5 x 5 by default; `la` amount -2..5, 1;
  the same `cx`, `cy`, `ca` for the colour, `ca` 0 by default), `gblur`
  (Gaussian blur: `sigma` 0.5, `sigmaV` -1 = the same, `steps` 1-6) and
  `cas` (ffmpeg's port of AMD's contrast-adaptive sharpening: `strength`
  0-1, 0.5 here; ffmpeg's own 0 changes almost nothing). In a loop it
  compounds. `"mode": "grain"` adds film grain (made here, not by ffmpeg):
  `amount` (its spread in 8-bit levels, 0-64, 4), `size` (grain width in
  pixels, 0-8, 0 = one pixel), `colour` (0 = brightness only, up to 1 = as
  much again in each channel on its own), `midtones` (0-1, 0.5: less grain
  near black and white, as on film). Each frame gets new grain in every
  cycle and at every save's finish, drawn from its place in the sequence
  and the cycle, so a rerun gives the same picture. Recipes saved with the earlier edge, unsharp or soften modes
  load as the nearest ffmpeg filter (the matrix sized from the old radius,
  along the old direction); levels, composite and camera sensor steps,
  taken out for being emulations rather than existing tools, are dropped.
- Resizes with bilinear, the cubics, the Lanczos family, Hermite or Magic
  Kernel take `"blur"`: 0.5-2, 1 by default; below 1 the filter is narrower
  (sharper, tighter and stronger halos), above 1 wider (softer). The page's
  "+ sharpen" button on a resize adds an unsharp step right after it.
- The resizes that overshoot at edges (bicubic, the Lanczos family,
  Mitchell, Magic Kernel, the EWA filters, DCT, FFT, wavelet 9/7) take
  `"antiring"`: 0 (off, the default) to 1. Each new pixel is clamped between
  the darkest and brightest input pixels it comes from (the two around it
  each way when enlarging, the ones it covers when shrinking), as mpv and
  libplacebo do. In a loop, overshoot compounds into halos and harsh edges:
  40 cycles of Lanczos down and up on hard-edged shapes went to 118% of the
  source's contrast and 146% of its fine detail; 0.75 kept the contrast at
  100% with no build-up; 1 is the most faithful but slowly softens.
- Ramps: a step's setting can move over the run. `"ramp": {"quality":
  {"to": 20, "cycles": 40}}` on a JPEG step written with `"quality": 80`
  runs cycle 1 (and the lead-in) at 80, moves in a straight line, reaches 20
  at cycle 40 and keeps it after; the finish at a save uses the value of the
  cycle it saves. Because the value is tied to the cycle, not to how many
  cycles the pass has, making a pass longer later never changes what an
  earlier cycle made. What can ramp: compression `quality`; enhance `la`,
  `ca`, `sigma`, `strength` and grain's `amount`, `size`, `colour`,
  `midtones`; resize `blur` and `antiring`. The start value must be written
  on the step, and both ends are checked like any setting. The hold
  strength ramps the same way with `"hold_ramp"`. The page's "ramp…" button
  on a step sets one.
- `"soft_clip"` (recipe-wide, 0 to 16 levels; 0, cut flat, by default):
  what a resize sends past black or white is rolled off smoothly over the
  last few levels (tanh) instead of cut flat, so a halo keeps a gentle
  shoulder rather than a flat plateau. It gives up a little range: over a
  loop black and white settle at 1 and 254 with 4 levels, 4 and 251 with 8,
  about 10 and 246 with 16. In linear light the knees sit where those
  stored levels fall. Only resizes; other steps are cut flat as before.
- Fixed-point resizes take `"phase_bits"` (1-8, 4 by default) and
  `"coef_bits"` (2-12, 6 by default). The saved frames' WebP quality
  (`"output": {"quality": 95, "sharp_yuv": true}`) is set under Finish.
- In the page every setting shows its default: menus mark it "(default)",
  and a setting that has been changed gets a grey "default …" beside it.
- `width`: pixels, `"source"`, or `"loop"`. Height follows the source aspect;
  for 810x1080 frames, multiples of 3 keep it exact.
- Model, `xbr`, `edi`, `vsr` and `irn` steps make their own size (the input
  times their factor) and take no `width`. To change the size after one, add
  a `resize` step with the method you want. Older recipes that gave these
  steps a `width` are converted on load into the step plus an `area` resize.
- There's no automatic resize between cycles. If no cycle has a step with a
  fixed size, so the frames would keep growing, the first cycle
  automatically starts with the lead-in; Build shows it as a dashed row.
- `lead_in` may be empty (`[]`, or "no lead-in" in Build): the loop then runs
  at the source size, and `"loop"` widths mean the source width.
- `finish`: a list of steps run on a copy at each save (e.g. one bicubic
  resize). Area lands them exactly on the source size; `[]` means just area.
- `land_on_source`: `true` (default) or `false`: save at whatever size the
  finish ends (`[]` then saves the loop frames as they are).
- `land_method`: the filter that lands the finish on the source size when
  its steps end elsewhere: `"area"` (default), `"fit_lanczos"` (keeps the
  most detail when shrinking, e.g. an AI ×4 landing on the source size, without
  inventing any), `"fit_bicubic"`, `"lanczos"`, `"bicubic"` or `"mitchell"`.
  In the GUI: Finish, "Ends at". To land an AI or edge step mid-recipe, its
  "+ resize…" menu adds a resize to the source or loop size, with fit
  Lanczos or area.
- `rounding`: `"srgb"` (default) or `"linear"` (harsh shadow banding).
- `precision`: `"fp16"` (default): AI models at their native precision,
  half where the model holds up in it (else bf16 or full by itself), on the
  Neural Engine wherever it's as fast as the GPU or faster (equal: within
  5%, the timing's noise), so the GPU is free for the rest and for other apps. The tools
  that aren't AI (resizes, edge upscalers, colour resolution, interlace,
  squash) move there by the same rule, each step at each frame size timed
  the first time and remembered in `weights/coreml/engines.json`: its own
  PyTorch captured as a network, so nothing is rewritten, but in half
  precision some of its 8-bit values come out a level or two apart, as the
  AI's do; a step further off than 2 levels, or with more than a quarter
  of its values off at all, stays. `"fp32"` (full precision,
  never the Neural Engine) is still read from recipe files and the command
  line, but the GUI always runs `"fp16"`.
  `bench ... --precision fp16` lets you compare without editing anything.
- `light`: `"linear"` or `"encoded"`, how plain resizes blend. A recipe
  file without it means `"linear"`; new recipes in the GUI start at
  `"encoded"`. Stored values blend the file's numbers, like most apps (fine
  bright detail darkens a little when shrunk); linear light blends like real
  light (bright edges stay bright), but in a loop it slowly brightens
  textured areas (about 10 of 255 over 25 cycles of area ÷4 → Lanczos with
  no hold). The `"source"` hold pulls that back after every step; the
  others only partly or not at all.
- `rotate`: `0` (default), `90`, `180` or `270`. The frames are turned that
  many degrees (counter-clockwise) for the whole pass and turned back when
  saved, so the same recipe decays in another direction (interlace lines,
  sideways colour smear, the edge methods' creep, the AI's grain) while the
  saved copies still line up with the source. With 90/270 the recipe's
  widths are of the turned frame.
- `hold_method`: how drift is held, `"source"` by default (recipes saved
  without one: `"classic"`, so earlier passes reproduce). Every kind of
  step shifts colour a little each pass (waifu2x darkens, IRN turns pink,
  Cinepak turns green, MPEG-1 darkens) and a loop piles it up. Never on a
  step whose point is the colour (GIF, 16-bit colour, fixed palettes, fax)
  or one that only turns or mirrors.
  - `"source"`: after every step, in the lead-in and finish too, the
    frame's coarse colour (averages over blocks of 8 pixels at the smaller
    size the step meets, in the stored values) is put back to the frame's
    own source, area-scaled to the step's size (and turned or mirrored as
    the frame is), as whole levels on a share of the pixels; detail, edges
    and noise stay the step's. The reference is read once at the start of
    a pass (each source frame at 192 px wide, stored values) and kept in
    `.work/` for resuming. Against a fixed reference no shift in the coarse colour piles up,
    not what each step leaves behind nor what steps do to each other: 60 cycles
    of shrink, WebP q80 and enlarge on a portrait kept the colours within
    half a level (old style: 7 levels brighter and paler). Adds `src` to the
    name.
  - `"classic"` (the old style): after every step in the cycles (the
    lead-in and finish run once, so they're left alone), the frame's coarse
    colour (averages over blocks of 8 pixels, in the light the
    resizes blend in; the stored values for codecs and filters) is put back
    to the step's input, as whole levels on a share of the pixels (an 8×8
    ordered dither, shifted each cycle); detail, edges and noise stay the
    step's.
  - With `"source"` or `"classic"`: `hold_space` is what is put back:
    `"rgb"` (all of it, the default), `"colour"` (hue and saturation only, in
    OKLab: light and dark areas move freely, so contrast and tone changes get
    through; on strongly saturated pictures the loop also pales a lot, the
    lightness can run off: hold all of it there) or `"lightness"` (OKLab L
    only: the colours drift). `hold_strength` (0-100, 100 by default) is the
    share of each step's drift taken back; it works every step, so even 50
    stays close and 10 takes back about half over a long loop;
    `"hold_ramp": {"to": 0, "cycles": 40}` moves it (see ramps). `hold_block`
    (4, 8, 16 or 32 pixels, 8 by default) is the size of the blocks whose
    averages are held; smaller holds finer colour areas but fights the steps
    more. `hold_alpha` (0-100 %, 0 = off) and `hold_black` (0 = off, 1 =
    pure black, up to 32: every channel below that level) leave source
    pixels out of the hold: less visible than that (sources with an alpha
    channel, e.g. from Mattes; a pass itself works on the colour only) or
    that dark (what a matte leaves where it cut, once the alpha is gone).
    They're counted in neither side's block averages and aren't changed, so
    a background doesn't pull the picture's colour; the pass reads which
    pixels those are once, up to 512 px wide (in `.work/`). Gaps steps
    always leave their own gaps out. `hold_detail` (0-100, 0 = off; the source hold only): the colour
    hold keeps each block's average, so contrast between areas stays, but the
    finest detail (the frame minus a slight blur) still wears away; this
    scales it back, block by block, toward how much of it the source has at
    the step's size, never past the source's own amount. It puts back the
    amount, not the detail itself: what's left is sharpened, and on fine
    grain it makes new grain. A loop smaller than the source can't hold
    detail finer than its own pixels. The source's lightness is read once at
    up to 512 px wide for it (in `.work/`). `"hold_detail_mode": "copy"`
    brings back the source's own fine detail instead: after every step the
    frame's finest lightness detail is moved `hold_detail`% of the way to
    the source frame's at that place, at the step's size (read from the
    source frames as each batch runs, nothing kept). At 100% the finest
    texture is the source's after every step; lower lets the loop's own wear
    show through. Like the amount mode it runs in the lead-in and finish
    too, so the saved frames get it at the saved size. Each adds to the name
    when it isn't the default (`holdC`, `h50`, `b4`, `d50`, `dcopy50`).
  - `"curves"`: at the end of each cycle, ffmpeg's curves filter pulls each
    channel's tones (the levels below which 1, 10, 25, 50, 75, 90 and 99% of
    the pixels sit) back toward the frame's as the lead-in left it, by at
    most `colour_hold` levels (`3` by default, `1` to `32`). Drift stays
    pinned; what a tool really does, usually far more, gets through. More
    levels pull harder and start to swing hues.
  - `"grey"`: at the end of each cycle, one gain per channel (ffmpeg's
    colorchannelmixer) brings each channel's average back to the frame's as
    the lead-in left it: a grey-card white balance with the lead-in as the
    card.
  - `"grayworld"`: at the end of each cycle, ffmpeg's grayworld filter as it
    is: each frame's average colour made neutral (a warm face goes toward
    grey once and is kept there).
  - `"off"`: drift piles up; adds `drift` to the name.

  The curves and grey references are read once, as each frame comes out of
  the lead-in (shrinking to the loop size alone moves the tones by up to 14
  levels), and kept in `.work/` for resuming. faceloop only reads the
  frames and sets the filters' numbers; ffmpeg changes the pixels. Recipes
  from before `hold_method`: `colour_hold: true` (or none) is the old style,
  `false` / `0` off, a number of levels curves. `curves` adds `curves` and
  the levels to the name, `grey` and `grayworld` their names.
- `output`: default `{"format": "webp", "quality": 95, "sharp_yuv": true}`;
  `"png"` also works.
- `alpha`: `"keep"` (default) or `"drop"`. With `keep`, sources with an
  alpha channel (going by the first frame) keep it through the pass: every
  step still works on the colour alone, and the alpha follows it. Turns
  and mirrors turn it, steps that keep the size keep it, and steps that
  change the size scale it: nearest, drop, gaps and area their own way
  (a pixel's alpha stays with it), everything else (smooth filters, AI
  models, edge upscalers, the landing) area-averaged when shrinking and
  bicubic when enlarging. Saved loops, the frames kept between saves,
  continuing a pass, contact sheets (on a checkerboard) and the saved
  frames all have it, and the colour hold leaves out source pixels less
  than half visible unless `hold_alpha` says otherwise. A pass that keeps
  an alpha has `rgba` in its folder name and its own code, so it's never
  taken for the same recipe run without it; sources without alpha give the
  same folder either way. `drop`: the alpha is ignored, as passes always
  did. A matte leaves black under what it cuts; before every step the
  colour under fully see-through pixels is filled in from the visible colour around it
  (push-pull), so shrinks, AI models and the landing blend picture into
  the edges, not the black a matte leaves there (a Lanczos loop on a
  matted picture: a dark rim of about 40 levels without it, none with it).
  Visible pixels, even barely visible ones, keep their colour; the saved
  frames have the filled-in colour under their see-through parts.

## Models

```bash
.venv/bin/python -m faceloop models list
```

The list shows every model id, its factor, and its label (`accuracy` or
`GAN`). Passes that use a GAN-labelled model get `_GAN` in their folder name.

**IRN weights** are only on the authors' Google Drive. Download any of
`IRN_x2.pth`, `IRN_x4.pth`, `IRN_x8.pth`, `IRN+_x4.pth` (GAN-trained) and
`IRN_x2_finetune.pth` (JPEG-robust) from
[their folder](https://drive.google.com/drive/folders/1ym6DvYNQegDrOy_4z733HxrULa1XIN92)
(linked from github.com/pkuxmq/Invertible-Image-Rescaling) and put them in
`weights/irn/`. Then run `selftest`, which checks they load and run.

Content-aware and edge-directed methods (no AI): in a resize step, pick
perceptual (or DPID); the "edge / pixel ×2" step does MMPX, DCCI, NEDI, ICBI, EEDI2 or NNEDI3
at ×2/×4/×8. EEDI2 and NNEDI3 are the original GPL-2 C++ filters in `faceloop/native/`,
compiled the first time you use them (needs Xcode's command line tools, which Homebrew
already installed). See SPEC.md for what each does and how it was checked. Kopf, EEDI3 and SwinIR were
removed as far slower than the alternatives (SPEC.md, "Removed for speed").

Apple's own upscalers, on a Mac: in the AI menu, "Apple super resolution ·
real-time" (VideoToolbox's low-latency super resolution, the machine-learning
upscaler macOS 26 has for live video; ×2 from frames of about 162×216 up to
540×720) and "· best" (its still-image super
resolution, ×4, which macOS downloads the first time; frames up to 1920
high);
in the edge & pixel-art menu, "MetalFX spatial" (Apple's upscaler for games,
macOS 13+, on the GPU; edge-adaptive, not AI). They run in a small Swift
program, `faceloop/native/apple_upscale.swift`, compiled with `swiftc` the
first time (Xcode's command line tools again), one per method and frame size
for the pass, on 8-bit codes like EEDI2's. macOS decides where VideoToolbox
runs (normally the Neural Engine). `FACELOOP_APPLE_TEST=1 .venv/bin/python -m
pytest tests/test_apple.py` tries all three on the Mac.

IRN is a heavy network on the GPU. The first time a pass uses it at a frame
size it also tries the Neural Engine (via Core ML,
`coremltools` from `requirements.txt`), checks the result matches, and uses
whichever is faster. The log says which and how fast. After pulling this
change, run `.venv/bin/python -m pip install -r requirements.txt` once.

**Cleanup at the same size (×1):** in the AI menu, "cleanup at the same
size". SCUNet (`scunet-real`, and `scunet-real-gan` which puts back crisp
texture) removes camera noise, grain and JPEG speckle; FBCNN (`fbcnn`)
removes JPEG blocks, ringing and colour smear, judging how hard each frame
was compressed. Neither changes the size, so they go anywhere: before an
upscaler for a cleaner start, after a compression step, or after an
upscaler to calm what it added. Both Apache-2.0, downloaded from the
authors' GitHub releases with the Models tab.

**Your own models:** put a `.pth` or `.safetensors` file in `weights/dropin/`.
Add a same-name `.json` to label it:

```json
{"label": "accuracy", "name": "HAT SRx4 ImageNet-pretrain"}
```

Unlabelled files count as GAN in folder names until you label them. Model
files are loaded with spandrel's restricted unpickler, so a model file can't
run code.

## Output

```
runs/
  catalog.csv
  <source folder>/
    demo_area162_near54-w2xcunetn1-area108-avv3-areaL+..._bicS_GAN_xxxx/
      <source>_<recipe>_c0025/  …_c0050/ ...
                            frames, named like the sources, .webp: the source, the recipe's
                            name and the cycle, so a copied loop still says what made it.
                            The recipe's name is the Name box on Build; empty, the preset it
                            was loaded from (unchanged), else its steps in short (area162-near54-bicL).
                            A preset changed since loading asks for a new name when queued,
                            suggested from what changed, at most two changes: <preset>-<changes>,
                            e.g. soft-jpg30-h60 (a step now JPEG 30, hold strength 60); a step
                            taken out is no<step>, a cycle dropped noB, a new pattern pat…, settings
                            use the folder-name flags; past two, -more (soft-jpg30-h60-more).
                            Numbered (-2) if another preset already has that name.
                            Adding a preset cycle joins its name onto the recipe's (soft+grain;
                            with-grain when it has none; removing the cycle takes it off).
                            The pass folder above keeps the code.
                            (passes begun before keep the names they started with)
      recipe.json           every setting + versions + model checksums
      drift.json            drift readings: each save against its source (below)
      log.txt
```

**Drift readings:** at every save, up to 16 frames spread through the
sequence are compared with their own source frame (both scaled to 512 px
wide), in OKLab, a perceptual colour space. Results shows them per pass (the
latest save on one line, every save in a table), Quick try under its strip,
and the log after each save:

- **colour**: how far the coarse colour (hue and saturation) moved, ×100,
  averaged over blocks about 1/16 of the width; **worst areas** the 95th
  percentile. Under 1 can't be seen; about 2 shows side by side.
- **tone**: the same for the blocks' lightness (light and dark areas moving).
- **lightness**: the average change, + brighter, − darker.
- **saturation**, **contrast** (the spread of lightness), **texture**
  (mid-sized detail, local contrast) and **detail** (the finest): % of the
  source's. A loop smaller than the source can't keep detail finer than its
  own pixels, so detail reads low there whatever holds it.
- **SSIM**: structural similarity of the lightness (1 = the same).
- **shift**: how far the picture moved, in source pixels (to about a tenth).

## Tests

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

With `ncnn` installed (in requirements-dev) and the weights downloaded, the
tests also compare the waifu2x port against the original ncnn runtime.

## Licence and credits

Copyright (C) 2026 Ben Gencarelle. faceloop is free software: you can
redistribute it and/or modify it under the terms of the GNU General Public
License as published by the Free Software Foundation, either version 3 of
the License, or (at your option) any later version (`LICENSE`). It comes
with no warranty.

It includes code from other projects under their own licences (GPL-2.0 or
later, LGPL-2.1 or later, MIT, BSD 3-Clause, Apache-2.0), all of which allow
this: `THIRD_PARTY_NOTICES.md` lists each with its copyright and licence
text. Model weights are downloaded, not included, and keep their own
licences.

`CREDITS.md` lists the people whose models, algorithms and tools this is
built on. Philip Hofmann's (Phips) models are CC BY 4.0: where work made
with them is shown, credit him, for example with a link to a page carrying
that list.
