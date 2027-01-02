# Reelcut

Makes a **highlight video** from a folder of drone and action-camera clips. An AI that runs on
your own PC looks at the footage, understands what is in it, and keeps only the interesting
parts: the moments you describe in your own words, such as "a lone tree in a field" or "boats on
the lake". Take-offs, landings, spins, hovering and empty stretches are left out.

Everything happens on your own computer. Nothing is uploaded, there are no accounts, and once
the AI model has been downloaded it works without the internet.

## Download

Download the newest **Reelcut-Setup** (an .exe file, 1.66 GB) from the
[Releases page](https://github.com/jakentta/reelcut/releases/latest) and double-click it. It
installs for your own Windows account; no administrator rights are needed. The first time Reelcut
starts, it downloads the AI model (about 3 to 6 GB, once).

Windows may say "Windows protected your PC", because the installer isn't signed with a paid
certificate. Click **More info**, then **Run anyway**.

From version 0.11 on, Reelcut updates itself: it looks for a new version on this page twice
a day, downloads it in the background, and installs it when you close Reelcut. Every update is
signed, and Reelcut installs only one whose signature matches its own key. The working version is
copied first, and comes back if the new one can't start. If the PC is switched off during an update,
it is tried again later; should Reelcut not open at all after that, install it once more from this
page (your edits and settings are kept). Untick "Update automatically" on the first page to
update by hand instead. **Check for updates**, next to it, looks for a new version straight away
and downloads it; **Update now**, which then shows below it, closes Reelcut, installs it and
opens Reelcut again. (Version 0.10 and earlier can't update themselves: install the newest version
from this page once.)

This is an early version. New in 0.30:

- "Steady this shot" steadies the shot you choose, and you set how far it may zoom in for that (up to 20 %).
- A double click on a slider, or on its name, puts it back to where it changes nothing, or to Reelcut's own choice.
- Steadied shots no longer tremble slightly.

New in 0.29: "Blacks" draws the darkest parts of a shot down to real black, a histogram shows how bright the picture really
is, and dark water or forest under a bright sky is no longer made too bright.

New in 0.28: people who talk in a noisy place, such as beside rushing water, are heard, the music goes up and down so slowly
that you don't notice it, and a shot's own sound stays at one level.

New in 0.27: with "Match the song", too, changing a shot leaves the others as they are, and "Fit the video to the song again"
fits it once, when you want that.

New in 0.26: the Preview plays by itself when the best moments have been found, the yellow part of the clip bar fills up
as its shot plays, and a picture that stands still is never picked.

New in 0.25: good views filmed by hand (phone, camera, action camera) are told from dull ones, so the better ones go
into the video.

New in 0.24: the sound of a single shot can be louder, quieter or silent, and a shot at a speed you set keeps
its sound.

New in 0.23: a shot plays at just the speed you set, to a hundredth; nothing jumps back to the beginning when you
change a shot; clips can be added to a video you have begun, and the edits you were in before stay on the first page.

New in 0.22: the line under the picture can be dragged to make the picture bigger or smaller.

New in 0.21: a bigger picture or the whole screen at the press of a button, and every shot shows its speed on its
picture: click it to change it.

New in 0.20: subtitles from what is said in the clips, as a file for YouTube or in the picture itself.

New in 0.19: what is said in the clips, as text while you edit.

New in 0.18: much more free music, a timeline to skip through a song, and a search box for the songs.

New in 0.17: another part of the same clip can be added as a shot of its own, by clicking a free part of the
bar that shows the clip or dragging across it.

New in 0.16: someone talking to the camera, as in a video blog, is kept whole, and clips that aren't from a
drone are judged by what matters in them (people, faces, what they are doing).

New in 0.15: Undo and Redo (Ctrl+Z, Ctrl+Y) for every change to the edit, and "Save as a timeline for
Premiere Pro" on the Video tab.

New in 0.14: a shot you change by hand keeps its length and leaves the other shots alone, "Keep this
length", yellow bars that go from beat to beat, and another style keeps the changes you made by hand.

New in 0.13: colour looks that can be combined, four new looks, film texture, shots that play when you
click them, the picture shown while you pull a yellow bar, and sharper 4K videos (0.13.1).

New in 0.12: the edit you have open is saved by itself, clips filmed on their side come out the right way
up, shots in which someone speaks keep their normal speed, long clips give more good moments, and Reelcut
says why when a video can't be made.

New in 0.11: automatic updates and a "Check for updates" button, slow motion and speeding up, the
options on tabs, over 1,100 songs that need no credit, and fewer good moments left out as repeats.

## What it does

1. You drop the clips you want into the window, or a whole folder of them (DJI drones, GoPro,
   DJI Osmo Action and similar). Only those clips are looked at, and a clip the AI has seen
   before is never looked at again.
2. You describe, in plain words, what you find interesting. (It starts with general words that suit
   most footage; your own give better picks.)
3. Reelcut takes a still every second or so, and the AI scores each one against your
   description. Sharpness, exposure and camera movement are checked too, and a part in which the picture
   stands still while the sound goes on (cameras sometimes end a clip that way) is never picked.
4. It picks the best moment from each clip, two from a longer one and up to one a minute from a
   clip of several minutes, leaves out repeats, and fits them to your music: every cut lands on a
   beat, and the best shot lands on the song's big moment. Where someone talks to the camera, as in
   a video blog, it keeps all of it, in whole sentences.
5. When that is done, a quick low-resolution preview of the whole video, with your music, starts to play by itself,
   so you notice it while you do something else. (Not when you are looking at a shot by then.)
6. You check the picks (click a shot to watch it; pull its yellow bars to change where it starts and
   ends, and you see the picture there as you pull), and only then make the final 4K video. Your original
   clips are never changed or moved.

You choose how long the video is: all the good moments, a set length (for example 2 minutes),
or exactly as long as your song. Shots are added, dropped, lengthened or shortened to fit, and
when the song is longer than the video it fades out or stops at the end, as you prefer.

Once you change a shot yourself (make it longer or shorter, take it out, put one in, move it), the
other shots stay as they are, and the video gets longer or shorter instead; a set length follows.
With "Match the song", Reelcut then says how much longer or shorter than the song the video is. You
can go on until it fits (the last shot can be pulled to end just with the song), or press "Fit the
video to the song again": the shots you changed stay, and Reelcut chooses the others anew.
If the length matters more all the time, tick "Keep this length when I change a shot": then the other
shots make up for each of your changes. (Up to version 0.26 they always did with "Match the song".)

The video is 4K when there is 4K footage, and 1080p when the clips are smaller (you can still
choose 4K; Reelcut then says it only enlarges them). It can be wide (16:9), tall (9:16, for
YouTube Shorts, Instagram Reels and TikTok) or square (1:1): a tall or square video is cut from
the wide picture, and in each shot the window goes where something stands out (a lone tree, a
house, a road), which you can see and drag on the picture. A title can fade in at the start, with
a smaller line under it, and a line of text at the end.

No music to hand? "Find free music…" suggests songs that suit the video: the AI judges its mood
from the shots and the style sets the pace. Every song offered is free to use on YouTube, also on
videos that earn money. You choose from:

- music that needs no credit at all: over 1,100 songs, from FreePD.com and from 36 artists who give
  their music away on the Free Music Archive, all public domain, or
- music that needs a credit in the video's description, which Reelcut saves next to the video: over
  1,300 songs from Free To Use (freetouse.com), about 260 cinematic pieces by Scott Buckley, and about 800
  from Kevin MacLeod's library (incompetech.com).

While you listen to a song, a timeline shows where it is playing: click it or drag the handle to hear a
later part. You can also search by song, artist or kind of music.

Talking to the camera is what a video blog is made of, so those parts go in however the picture
scores: from just before the first word to just after the last one, longer than the style's shots if
need be. With a set length they take up about half the video at most, unless there is little else to
show, and only whole sentences are left out. The shots say "Talking to the camera", and you change
them like any other. Untick "Keep the parts where someone talks to the camera" to have them judged
like the rest of the footage.

Drones record no sound, so with drone clips you hear only the music. Clips from a phone or an
action camera have their own sound: Reelcut keeps what people say (or all of it, under the music)
and lowers the music smoothly while someone speaks, or calls out beside a rapid or in strong wind.

The sound of a single shot can be set too: louder (up to four times), quieter or silent, and all of it or only
what is said. Click the loudspeaker on the shot's picture and choose, or use the slider under the clip. So one shot
can have its waves or its engine while the others keep only the speech, one loud bit can be turned down, or a
single shot can be heard in a video that otherwise has only music.

With music, every cut lands on a beat (or on the first beat of a bar, in the Calm style), and
each dissolve lasts whole beats and finishes on its beat. Shots are a little longer where the
music is quiet and shorter where it is loud, and "Best shot on the song's big moment" brings the
best shot in exactly where the chorus or the drop begins.

Wind can make a drone shot shake. Reelcut finds the shots that shake and steadies just those
(you can turn it off); each one is labelled "Steadied" in the window, and shots that don't shake
are left exactly as filmed. To steady a shot yourself, click it and tick "Steady this shot" beside its
yellow bars: it also takes out slower swaying, and "Zoom in" says how far the picture may be zoomed in for
that (5 % unless you change it, up to 20 %). It is zoomed in no further than it needs. Untick it to leave a
shot as filmed.

A shot you click plays the way it is set: with its brightness, blacks and warmth, the looks and the film texture,
steadied, and at its own speed. Move a slider while it plays, and you see it change. Press **Before / after** to see
it as it was filmed on the left of a line and as it will be in the video on the right, also while it plays. You can drag
the line.

Every slider goes back to where it changes nothing (or to Reelcut's choice) with a double click on it or on its name.

Shots where the picture moves fast (a quick turn, a fast fly-by) play in slow motion, at half
speed: only clips filmed at 50 frames a second or more, so that it stays smooth. Slow, steady
passes can play 2 or 3 times as fast instead, so they don't drag; that one is off unless you tick
it, and the note under it names the shots it would speed up. Clips filmed at 100 or 120 frames
a second (a GoPro's slow-motion setting) play at half speed, whatever the picture does: in a
50 or 60 fps video that shows (nearly) every frame the camera took. That option shows only when
there are such clips, and you can untick it. Shots in which someone speaks play at normal speed, so
that you hear them; for the 100 and 120 fps clips one more tick slows those too, without their
sound (you can turn it on again for a single shot). Either way a shot keeps its length in the video: it shows less of its clip, or more. With cuts on
the beat, a shot that a cut would trim a little plays up to 10 % faster instead, too little to notice, and
keeps all of its moment.

You can set any shot's speed yourself, from a quarter speed (0.25×) to 4 times as fast, to a hundredth:
click the speed on its picture (1×, ½×) and choose one, or use the slider under the clip, or type the number
next to it. The shot then plays at exactly that speed, when you click it and in the Preview as well as in the
video. If its clip is too short for that, the shot gets shorter, not slower. Its own sound goes with it, slower or
faster but never higher or lower: voices stay the voices they are.

When every shot is HLG (HDR) footage, the video stays HDR: 10-bit H.265 in HLG, labelled so
that YouTube recognises it as HDR. Otherwise everything is converted to normal colour, with the
bright parts of HDR footage (a sunny field, the sky) eased in rather than cut off.

You can give the whole video a look, or several at the same time (Warm and Cinematic together, for
example), each as strong or as faint as you like:

- **Natural**, **Warm**, **Vivid**, **Cinematic** and **Muted film**;
- **Teal and orange**: shadows and skies toward teal, skin and warm light toward orange;
- **Film density**: strong colours get deeper and darker instead of brighter, with cyan in the
  shadows, as on the film that cinemas used to show;
- **Moody with a pop**: cool, faded shadows that never go quite black, while one warm thing (a face, a
  red light) keeps its colour;
- **Retro neon**: a washed-out cyan and magenta;
- or your own `.cube` file.

**Film texture** adds what film and old lenses did to a picture: a red-orange edge around bright
lights, a soft glow, and film grain, with a slider for each. There are sliders for brightness,
contrast, blacks, saturation, warmth and tint too. The shot in the window shows it all at once. A shot that looks bluer or yellower than the others
has its own cooler/warmer slider, and one whose dark water or forest looks grey has its own slider for
the blacks: it draws only the darkest parts down. These are fixed changes of colour that you choose, not AI.

Press **Histogram** to see how bright the picture really is, from black at the left to white at the
right, as it will be in the video: also for a shot played by itself, and while you move a slider. It says
how dark the darkest parts are and how bright the brightest, and when some of them are pure black or white.

Clips filmed in DJI's flat D-Log M colour are recognised: Reelcut asks once for DJI's free
conversion file for your camera ([dji.com/lut](https://www.dji.com/lut)) and turns them into
normal colour before anything else is done with them.

Clips filmed with the camera turned on its side, or upside down, are shown and used the right way
up. In a wide video, a shot filmed upright is cut to a wide window, which you can drag.

Clips from several cameras go into one video in the order they were filmed, also when the clock of one of them
is set to another time zone. A clip that can't be read (damaged, or on a disk that isn't connected) is left out
and named, and Reelcut goes on with the others.

Every video Reelcut makes has its edit saved next to it, so you can reopen it later (drop the
video into the window), change anything, and make it again. The edit you are working on is saved by
itself as well, a few seconds after every change: when you start Reelcut again, **Carry on with it**
on the first page puts it back as you left it.

You can have several videos on the go. When you begin another one, or start afresh, the edit you were in stays behind
the button **Earlier edits…** on the first page, if you had changed its shots, their order, its text or its colours by
hand: choose it there and go on where you were. Reelcut keeps the last 30. A video of wholly other clips begins without
the text and the colours of the one before.

**More clips for a video you have begun.** "← Change the clips" goes back to the list. Drop more clips there and press
**Add the new clips to it**: Reelcut finds their best moments and puts them in the edit, each after the shot filmed
before it, marked "New". The shots that were there stay just as you made them. (If "Keep this length when I change a
shot" is ticked, the ones you haven't changed make room.) That works for the edit of last time too, right after Reelcut
starts. When you take clips off the list, or write something else to look for, and press the big button, Reelcut asks
first: keep the changes you made by hand, or start afresh. Undo brings back the edit as it was, and so does "Earlier
edits…".

**A bigger picture.** Drag the line under the picture up or down: what is below it then scrolls, and Reelcut
remembers the height. (On a low screen, such as a laptop's, it scrolls from the start, or there would be little left of
the picture.) "Bigger", under the picture, puts the shots and the sliders away for as long as you want.
"Full screen" (or F11, or a double click on the picture) shows nothing but the picture; Esc goes back. The Preview
is made from small copies, so it looks softer that large than the finished video will. The window opens as you left
it: as large, at the same place, or filling the screen.

**Looking through the video.** Click anywhere on the timeline to go there, or drag along it: the picture
follows, through the whole video, even while its Preview is still being made. When you untick a shot, change its
speed or move it, you stay where you are: the row of shots doesn't move, and the line on the timeline stays at the
same moment. If the shot you untick is the one you clicked, the one after it is chosen instead. The Delete key unticks
the chosen shot too, and the arrow keys go from shot to shot.

**Undo** and **Redo** (Ctrl+Z and Ctrl+Y, or the buttons above the picture) take back any change to the
edit and bring it again: a shot's length, the order, the ticks, the style, the music, the colours, the
text. Point at the button to see what it takes back. The last 100 changes are kept, until you start or
open another edit.

**What is said, as text.** Tick "Show what is said, as text" on the Speech tab, and an AI on your PC writes
down what is said in the clips. The words show under the picture as a shot or the Preview plays, and the tab
lists them line by line with their times: in the video, or in the whole clip of the shot you clicked (what
isn't in the video is grey). Click a line to hear it, and put right what was misheard with "Correct the
text…". It knows 25 European languages, English and Finnish among them, and hears by itself which one is
spoken. Expect mistakes where there is wind, water or a distant voice, and more of them in Finnish than in
English.

**Subtitles** from that text, at the bottom of the same tab:

- *As a file* saves a small .srt file next to the video, with the same name. Add it to the video on YouTube, and
  viewers can turn the subtitles on and off.
- *In the picture* makes them part of the video, also in the Preview. Everybody sees them, and they can't be
  turned off.

They hold your corrections, and only what is heard in the video. A timeline for Premiere Pro gets the file too.

Want to go on in Adobe Premiere Pro? **Save as a timeline for Premiere Pro**, on the Video tab, saves a
small file in the Output folder. In Premiere Pro, choose File > Import and pick it: you get the edit as a
timeline with your original clips, every shot in its place to the frame, with its speed, the transitions,
the window of a tall or square video, the music with its fades, and the clips' own sound, as loud as you set it.

- The clips aren't copied, so leave them where they are.
- The looks and colours, the steadying, the held exposure, the film texture and the text are not in it:
  such a file can't hold them. Reelcut tells you what your edit has of these.
- Premiere Pro reads only dissolves, fades through black and wipes from such a file. Any other transition
  becomes a dissolve of the same length.
- A shot at another speed sounds higher or lower there. To put that right, select it on the timeline, choose
  Clip > Speed/Duration and tick "Maintain Audio Pitch".

It was tried with Premiere Pro 2027. The file is the older Final Cut Pro 7 kind (XML), which some other
editing programs open too; those haven't been tried.

## What it needs

- Windows 10 or 11, 64-bit (tested on Windows 11)
- An NVIDIA graphics card with 8 GB or more of video memory (for example an RTX 3060 Ti)
- About 12 GB of free disk space: 3 GB for the program, 3 to 6 GB for the AI model, and room for
  the stills and preview copies (and 0.7 GB for the speech AI, if you want what is said as text)

## Privacy

- Your clips, stills and videos never leave your computer.
- Reelcut goes online only to download, once, the AI model and the small speech finder (and the speech AI
  from huggingface.co, if you turn on the text of what is said; the listening itself is done on your PC), and,
  when you click "Find free music…", to read Kevin MacLeod's list and download the song you listen to
  or choose (from incompetech.com, freetouse.com or scottbuckley.com.au, or the no-credit music from
  huggingface.co or archive.org), and, unless you
  untick "Update automatically", to look for a new version of Reelcut on its GitHub page twice a
  day (and when you click "Check for updates"). Nothing about your clips is sent anywhere.
- The AI model, the stills, the AI's answers and the small preview copies are kept in a
  `.reelcut` folder in your user folder (`%USERPROFILE%\.reelcut`).
- From DJI clips Reelcut also reads where the drone was while filming (to tell when two moments
  show the same view). That too stays in that folder: it goes into no video or saved edit.

## The space it uses

Nothing is ever written next to your clips except the videos you make (in an `Output` folder).
In Reelcut's own folder it keeps, for each clip it has seen:

- the AI's answers and the measurements (light, shake): small, under half a MB a clip, and always
  kept, so the AI never has to look at a clip again; with them the text of what is said, if you want it;
- the stills the AI looked at and a small preview copy: about 30 MB a minute of footage. They can
  be made again (the stills in a few seconds, the preview copy in the background), so those of
  clips not used for two months are cleared by themselves.

"Free up space…" on the first page shows what it all takes, clears the stills and preview copies
of every clip not on the list, and offers to remove an AI model this PC doesn't use (one that was
tried and found too big for the graphics card), or the speech AI.

## Source code and licence

Reelcut is open source under the [MIT licence](LICENSE): you may use, change and share it, also
in your own programs, as long as the licence text stays with it. Reelcut is written with the help
of the AI assistant Claude, directed by its owner.

Parts that come with the program, and their licences:

| Part | What it does | Licence |
|---|---|---|
| [Ollama](https://github.com/ollama/ollama) | Runs the AI model on the graphics card | MIT |
| [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) | The AI model that looks at the footage (downloaded on first run, not included in the download) | Apache 2.0 |
| [FFmpeg](https://ffmpeg.org) | Reads and writes video, using the graphics card | LGPL 3 (the "lgpl" build from [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds)) |
| NVIDIA CUDA runtime libraries | Come with Ollama, let it use the graphics card | NVIDIA CUDA licence (may be shared with programs) |
| [Python](https://www.python.org), [NumPy](https://numpy.org), [OpenCV](https://opencv.org), [Pillow](https://python-pillow.org) | The program itself, image checks, following the picture for steadying | PSF, BSD, Apache 2.0, MIT-CMU |
| [Qt for Python (PySide6)](https://www.qt.io/qt-for-python) | The window and the video player | LGPL 3 |
| [ONNX Runtime](https://onnxruntime.ai) | Runs the speech finder on the main processor | MIT |
| [Silero VAD](https://github.com/snakers4/silero-vad) | Finds where someone speaks in a clip (2 MB, downloaded on first use) | MIT |
| [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) by NVIDIA, [converted for ONNX Runtime](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx) by istupakov | Writes down what is said (660 MB, downloaded only if you turn it on) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

The free music is not part of Reelcut: a song is downloaded only when you listen to it or choose it.

- Music from FreePD.com was given away as "Free for Commercial Use, Free Of Royalties, Free Of
  Attribution, Creative Commons 0" ([its front page](http://web.archive.org/web/20240528025710/https://www.freepd.com/),
  as archived in 2024). The site closed in 2025; the songs come from copies of it at
  [Hugging Face](https://huggingface.co/datasets/Youmiel/FreePD-Data) and the
  [Internet Archive](https://archive.org/details/freepd). Reelcut offers only songs listed on
  FreePD's own pages, leaves out any whose file is tagged with a licence that asks for credit,
  and checks every download against the file's known MD5. `tools\build_freepd_index.py` made the
  list (`reelcut\freepd.json`).
- About 970 songs by 36 artists who give their music away on the
  [Free Music Archive](https://freemusicarchive.org), HoliznaCC0, Komiku, TRG Banks and Loyalty Freak
  Music among them: each song's own page there says it is "licensed under a CC0 1.0 Universal
  License" (public domain, no credit needed), and Reelcut keeps the address of that page with every
  song. The files come from [a public copy of the archive's CC0 songs](https://huggingface.co/datasets/SoundSafari/Public-Domain-Music)
  at Hugging Face, where a song starts within a few seconds. Only copies with the very size of the
  artist's own file are used, and every download is checked against its known SHA-256. Left out are
  songs with singing or talking (found with the same speech finder that listens to your clips), songs
  under 45 seconds or over 10 minutes, noise, recorded classical music, and holiday or horror songs.
  27 songs by Ondrosik come from the artist's own catalogue at the
  [Internet Archive](https://archive.org/details/Ondrosik-Free-music-catalog), also marked CC0 there.
  `tools\build_cc0_index.py` made the list (`reelcut\cc0.json`). One thing to know: some of these
  songs have been wrongly claimed on YouTube by others in the past; the note Reelcut saves next to
  the video shows where the song came from and its licence, which is what is needed to dispute such
  a claim.
- Music from [incompetech.com](https://incompetech.com) is by Kevin MacLeod, under
  [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/), which asks for
  the credit Reelcut writes out.
- Music by [Scott Buckley](https://www.scottbuckley.com.au/library/) is under the same licence.
- Music from [Free To Use](https://freetouse.com/music), by 55 artists, is under the
  [Free To Use License](https://freetouse.com/license): free in videos people post on YouTube and other
  social media, earning money included, with the credit in the description. It is not free for videos made
  by or for a company or a brand. The site lets programs that earn nothing, like this one, use its list; a
  song it has moved to its paid ones isn't downloaded. `tools\build_credited_index.py` made the list of
  these two (`reelcut\credited.json`): only names, lengths and feels, the songs stay where they are.
  For both, put the credit in before the video goes public, or YouTube may show a claim.

These licences all allow Reelcut to include them. The full licence texts come with the program,
in `THIRD-PARTY-NOTICES.txt`.

## How it chooses the AI model

Reelcut uses the larger Qwen3-VL 8B model when it fits completely in the graphics card's memory,
and otherwise the 4B model, which fits in 8 GB with room to spare. A card with less than 10 GB
goes straight to the 4B model, so the 8B one is never downloaded just to find out it doesn't fit. Running part of a model on the
main processor instead would make the analysis many times slower. On an RTX 3060 Ti (8 GB) the 4B
model looks at three stills in about 3 seconds, so 25 minutes of footage takes about 25 minutes.

## For developers

You need Windows 11, Python 3.13 and an NVIDIA graphics card. Set up the Python environment once:

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download the helper programs (Ollama and FFmpeg, about 1.9 GB) into `runtime\`:

```powershell
.venv\Scripts\python.exe tools\get_runtime.py
```

Test how well the AI picks moments from a folder of clips. It prints the picks and saves two
contact sheets in `picks\`: the picks with the AI's descriptions, and every clip with its score
line. The AI model (3.3 GB) is downloaded the first time.

```powershell
.venv\Scripts\python.exe tools\proof_of_picks.py "D:\Videos\Flight" --interests "lone trees, the town from above"
```

Options: `--style calm|balanced|upbeat|quick` (shot length), `--target 120` (seconds),
`--every 1` (seconds between the stills the AI sees), `--only NAME` (some clips only).
Stills, checks and AI answers are cached in `%USERPROFILE%\.reelcut\cache`, so a second run
with a different style or length takes seconds.

Start the window (or double-click `Start Reelcut.cmd`):

```powershell
.venv\Scripts\pythonw.exe -m reelcut
```

The window does everything below: drop in clips or folders, let the AI find the moments, change the edit
(tick, untick, drag, trim, style, length, music), watch the Preview, make the video. While the
AI works it also makes small 960x540 preview copies of the clips (cached), so the Preview of the
whole edit is ready in seconds and every change updates it by itself.

The Style at the top of the options sets how the video feels:

| Style    | Shots    | Between the shots                            | With music, cuts on    |
|----------|----------|----------------------------------------------|------------------------|
| Calm     | 6–12 s   | slow dissolves (2 s)                          | the first beat of a bar |
| Balanced | 4–8 s    | short dissolves (0.8 s) and hard cuts        | any beat               |
| Upbeat   | 2–4 s    | mostly hard cuts, some quick wipes and zooms | any beat               |
| Quick    | 1–2.5 s  | hard cuts                                    | any beat               |

"More choices" shows the details: the shortest and longest shot, which transitions to use (hard
cut, dissolve, fade through black or white, blur dissolve, wipe, soft wipe, push, slide over,
zoom, circle, pixelate; tick one to use it throughout or several to take turns), how long they
last, and where in the music the cuts may go (any beat, the first beat of a bar, every 2 bars or
every 4 bars). Changing any of them makes the style "Custom". New shot lengths pick the moments again in
about a second, without the AI. Shots whose start or end you set yourself stay in the video just as
you set them.

**Changing shots by hand.** A change to one shot leaves the lengths of the others alone. With the
cuts on the beat, a yellow bar moves from beat to beat, so every later cut still lands on one; to
place a shot exactly, drag the middle of the yellow part, or untick "Cut on the beat". A song's
beats are never quite even, so another shot may still get a few hundredths of a second longer or
shorter, and when a different shot comes first, up to half a beat. A shot you set yourself never
does. Options (sound, speed, colour and so on) don't change the lengths after that either. The other
shots are cut again only when you ask for something that needs it: another length, another style, or
the best shot on the song's big moment. Another song moves each cut to its nearest beat. When the
shots you chose can't add up to a length you ask for, the video comes as near to it as they allow, and
Reelcut says so.

**Another part of the same clip.** The bar under the pictures shows the whole clip of the shot you clicked,
with the shot in yellow, which fills up as the shot plays. Click a free part of it, or drag across exactly the part you
want: that becomes a shot of its own, next to the first one, and you can do it as often as there is room. It starts and
ends where you set it, and Reelcut then keeps the clip's other shots in the video too. Click another shot of the same clip
in the bar to change that one. Untick the new shot, or use Undo, to take it out again.

**Talking to the camera.** Footage from a drone and footage of people need different questions.
Asked what it asks about a drone's clips, the AI described a man speaking to the camera quite
rightly, and gave him 3 of 10, less than an empty swimming pool. So for every clip that isn't from a
drone it answers another set: who is there and what they are doing, whether a face near the camera
is turned to it in each still, whether that person seems to be speaking to it, and whether something
covers the lens. A hand-held camera isn't marked down for moving while a face stays in the picture,
and one that only looks around, with nobody there, is.

The picture alone can't tell talking from smiling, nor the sound whose voice it is, so it takes
both: a sentence that the speech finder hears (the same one that lowers the music) while the AI sees
someone speak to the camera. What is said just before and after, with the face still there, belongs
to it, and so does a look away of up to 10 seconds to what is being talked about. Two seconds of
silence end it. On 23 clips filmed at a swimming pool it found the talking in seven of the eight
clips with some, and none in the others. Such a shot is as long as what is said, so it doesn't take
the style's length or move to a beat; the shots around it do. It is longer by the transitions at its
ends, so that nothing is said under a dissolve, and two of them from one clip follow each other with
a hard cut. An edit made with version 0.15 or older opens with the moments it had; go back to the
clips and start again to have them chosen the new way (the AI then looks at the clips that aren't
from a drone once more: about a second for every second of footage).

**Good and dull views.** That second set of questions is about people, and a small AI model asked for
a score likes to stay with one number: of 40 views filmed by hand it gave 24 a 6 and 13 a 5, whatever
they showed. So where nobody is near, it is asked a few plain yes-or-no questions more, about one still:
would people stop here to take a photo, is there something special to see, is it an everyday sight, is it
spoiled by a dirty windscreen? What counts is how sure it is of each answer. Of all the pairs of those
views in which one is clearly better, the old score put 63% in the right order, and these answers 93%.
Clips from a drone, people and talking to the camera are judged as before, and a view with somebody in
it can only gain by the new questions. They take about a second more for every three seconds of footage
with nobody near. Clips filmed by hand that the AI has seen before get these questions, and only these,
the next time they are used for a new edit; an edit made with version 0.24 or older opens with the
moments it had.

**No skipping ahead along one camera move.** Two bits of one long, steady drone flight, a few
seconds apart, look like the video skipped ahead when they follow each other, and a dissolve
between them only draws attention to it. So Reelcut never joins two shots where the camera simply
carried on: a clip gives a further shot only where it shows a new view, and shots never grow
towards each other until they would. DJI drones record in every frame where the camera points and
where the drone is, so for their clips a new view means the camera turned at least 30 degrees or
tilted 15, or the drone flew 250 metres on. For other cameras the moments must be at least 30
seconds apart. Two clips filmed one straight after the other count as one move too. When that
leaves too little footage for the length you want, shots run longer than the style's longest (up
to twice as long, and only as much as needed), so each one plays on rather than skipping ahead. Shots you tick always go in,
and in the shot list a bit left out this way names the shot it would only carry on from.

**Evening out the brightness.** A drone's auto exposure leaves some moments darker or brighter
than the rest, and in an edit that stands out. Reelcut measures the light through every clip
(about 4 seconds per clip, on the graphics card, remembered afterwards), works out the middle
brightness of the shots in the video, and brings each shot 70 % of the way towards it, by at most
1.5 stops. The correction works on the light itself (HLG or normal colour, before any conversion),
so a brightened shot never has its highlights pushed past what the format holds, and a shot with
no real darks (haze, a frame full of yellow canola) gets a gentle black point. A shot that is dark
although it holds bright parts (dark water under a bright sky) is brightened less or not at all: it isn't
short of light, and brightened it looked grey and overexposed. It's on by
default ("Even out the brightness of the shots", under Video); click a shot to set its own
brightness with the slider, or put it back to Reelcut's choice. Making a 4K video with the
corrections takes about 1.7 times as long; the Preview uses a quick 8-bit version of the same
curve.

**Holding the exposure steady within a shot.** The camera's auto exposure also changes *during*
a shot: when the drone tilts up and the sky comes into view, or the sun does, the camera turns its
exposure down and the ground goes darker with it, then brighter again (in one test clip by more
than two stops in two seconds). DJI drones record the exposure of every frame in the clip itself
(the ISO and shutter speed, along with the gimbal's tilt), and Reelcut reads that record (half a
second a clip). Within each shot it undoes the camera's changes frame by frame, around the shot's
own middle, as if the exposure had been locked for the shot, the way drone pilots avoid it. The
picture doesn't always follow the camera's record stop for stop (in test clips 0.3 to 0.8 of a
stop for each stop recorded, and it varies within a clip), so each shot is evened out only as far
as its picture followed: twice a second, Reelcut compares how much the same spots in the picture got
brighter or darker with what the camera recorded. In 289 test shots this evened out the same
spots' swings by about 45 % and made none worse; undoing the record fully made 60 of them worse.
Where the hold brightens frames that have bright highlights, they are eased into the top of the
range (like film's shoulder) instead of being cut off, and frames with the sun in them are not
pushed far. Shots whose correction would be under 0.15 of a stop are left as filmed (that little
doesn't show). It's on by default ("Hold the exposure steady within shots", under Video); the note
under it names the shots it evens out. Clips from cameras that don't record their exposure are
left as filmed.

**Steadying shaky shots.** After making the preview copies, Reelcut follows how the picture
moves through each clip (about a fifth of a second per second of footage, on the processor, in
the background, remembered afterwards): it finds a few hundred corners in one frame, follows them
into the next with OpenCV's optical flow, and fits one movement to all of them, so a passing
bird or car doesn't count. The path the camera meant to take is that movement smoothed over a
third of a second; what is left over is shake. The left and right halves of the picture are also
followed apart: real shake moves both alike, while flying forward (the near ground passing faster
than the far) and the tracking's own small errors don't, so only what both agree on counts. A shot
that shakes by 3 pixels or more (in a 4K frame) is steadied: a slightly smaller window moves with
the shake, frame by frame (by parts of a pixel: in whole pixels the picture trembled), and is enlarged
back to the full frame, by 1 to 5 % depending on how much it shakes. Fast camera moves are left alone (the shake doesn't show while the picture sweeps
past), and steadying eases in and out around them. It's on by default ("Steady the shots that
shake", under Video); the note under it names the shots it steadies, and so does a label on
each. With it off, the same shots are labelled "Shakes". No AI is needed for this: it is the
standard way of stabilising video. It takes out the small, quick shake well (in a test, 10 pixels
of made-up shake came down to less than half a pixel); a gust that throws the camera about can still show. The small
copies it follows have 30 pictures a second. For a clip filmed at another rate that doesn't go into 30 evenly
(24, 25 or 50), the path is put back on the moments the pictures were really taken, or a smooth
pan would look like shake; and the window's place is worked out for the very pictures the video shows.
"Steady this shot" does more. It follows the middle of the picture, so that flying or walking forward (the
picture grows) is no shake, and looks for the calmest way the picture can go without the window ever leaving the
frame, measured from the shot's own slow movement (its path smoothed over two seconds): a pan stays a pan. On three
real drone shots, allowed 5 %, that left between a quarter and two thirds of the shaking and swaying in the distance;
near branches and grass still move past as they did. A picture with too little in it to follow (fog, plain water) is left as filmed, and it says so.

**Cutting on the beat.** When a song is chosen, Reelcut listens to it once (about a second,
remembered afterwards; NumPy only, no AI): it finds where notes and drums hit, the tempo at which
those hits repeat, every beat (allowed to drift a little where the musician speeds up or slows
down), the first beat of each bar (where the chords change and the bass hits hardest), how loud
the music is at each beat, and its big moment (the bar where it gets much louder and stays loud).
On 18 songs with a known tempo it found 13 exactly, one at double speed, and was off on a slow
ballad and three swing songs; on made-up drum tracks it finds the beats within 17 ms and every bar.
Then every cut is moved onto the music: all of them at once, so the video keeps its exact length
and no shot runs out of footage, while each shot stays as near its length as the beats allow,
within the style's shortest and longest (the shots are chosen for the lengths the beats allow
there; only when the footage runs short does a shot go a little over). Dissolves last whole beats
and finish on their beat.
Shots are up to 20 % longer where the music is quiet and 20 % shorter where it is loud, and with
"Match the song" the last shot is a long one. When the bars are too far apart for the style's
shot lengths, closer beats are used. Shots you trimmed by hand keep the start and end you gave them.
The beats are drawn under the shots (taller marks where a bar starts) with the big moment marked.
If the beats sound a little early or late, "Move them" shifts them by a few thousandths of a
second, and "Bars start a beat later" fixes bars that were found a beat off. "Cut on the beat"
turns it all off. Every cut falls on the video frame nearest its time (before this, with many
hard cuts, the cuts drifted later by about a frame a shot).

**Tall and square videos.** A tall video keeps a window the full height of the picture and a
third of its width (1216 pixels of a 4K frame, so 1080 × 1920 is as sharp as it gets; Reelcut
suggests it and says so if you choose 4K). The middle of the picture is a fair guess, but a lone
tree or a house off to one side would be cut away, so Reelcut looks for what stands out from its
surroundings: the "spectral residual" method (Hou and Zhang, 2007), which finds what is unlike the
rest of the picture's texture, with no AI. It looks at the preview copy's keyframes, twice a
second (a second or two a clip, in the background, remembered afterwards), and puts each shot's
window where it holds the most of what stands out during that shot, as long as that is clearly
more than the middle holds (otherwise the window stays in the middle). On 16 shots of a test video
it kept the lone trees, a farm road and the silos that the middle would have cut in half or left
out. Click a shot to see its window (the rest of the picture dimmed), drag it over the
picture or use the slider under the shot, and "Reelcut's choice" puts it back. A square video
works the same way (from 4K, a 2160 × 2160 window, no scaling). Footage of another shape (a tall
phone clip in a wide video) gets a window that moves up and down instead.

**Title and end text.** Type a title, a smaller line under it (a place or a date) and text for the
end, under Text. They are drawn once as pictures (Windows' own Segoe UI font, white with a soft
shadow so they read on a bright sky or a yellow field) and faded in and out over the video: the
title from just after the start for about four seconds, the end text over the last five, fading
out with the video. A long title is made smaller, or put on two lines, to fit a tall video. In an
HDR video the text is the white of paper (about 200 nits), not the brightest the screen can show.

**HDR footage in a normal-colour video.** HLG footage holds far more brightness than normal
colour can show: the white of paper sits three quarters of the way up, and everything above it is
room for highlights. The usual conversion puts that white at the very top of normal colour and
cuts off everything brighter. In bright daylight that is a canola field, a sunny road and most of
the sky, which came out as flat colour with no texture (30-74 % of the picture in the test clips),
and the mid-tones a fifth too bright. Reelcut converts the way the broadcasters' guide to HLG
(ITU-R BT.2408) recommends: mid-tones go where the guide puts them (grass at half brightness,
white at 90 %), highlights are eased into the top instead of cut off, so crops and clouds keep
their texture, and colours too vivid for normal colour are moved gently toward grey of the same
brightness rather than clipped. It is worked out once as a colour table that ffmpeg applies,
which takes slightly longer than the usual conversion (about 2 s more per 4 s of 4K footage).
The Preview's copies and the shots' pictures are converted the same way, so the window shows what
the video will. (The AI's answers about earlier stills are kept: they are saved by clip and time,
so only the stills themselves are made again, in a few seconds per clip.)

**Colour looks.** A look is worked out on the finished normal-colour picture, in a colour space
made after the eye (Oklab), where lightness, hue and colourfulness can each be changed without
moving the others. Contrast is a soft curve that keeps black and white in place; more saturation
lifts faint colours most and leaves the most vivid ones alone, so a canola field doesn't turn into
one flat neon patch and reds stay red; warmth and tint move the white point as a camera's white
balance does. Blacks take light away from the darkest parts only, less and less toward the middle (at -50 mid
grey loses an eighth of a stop), and by lightness: done to red, green and blue each for itself, dark water turned
red and blue. Colours pushed past what a screen can show are eased in, never cut off. With no look
and the sliders at zero, nothing at all is changed. The brightness slider works on the original
light instead, together with each shot's own correction.

Several looks are worked out one after the other, always in the same order whichever was ticked
first, with your own `.cube` file last; each works on the colours the one before it left. Teal and
orange turns blues to teal, quietens greens, and gives skin and golden light a little more orange,
while reds stay red. Film density works like the dyes in film, which take light away: the more
colourful something is, the darker and deeper it gets, which a saturation slider can't do. Moody with
a pop calms every colour but the warm ones.

An HDR video gets the same look as the Preview: the change the looks make in normal colour is
carried over to the HDR colours, and the highlights keep their extra brightness. That is also how
a `.cube` file, which is made for normal (Rec.709) colour, works in an HDR video. Reelcut keeps a
copy of your `.cube` file in its own folder, so a reopened video still finds it. However many looks
there are, everything ends up in one colour table per shot that ffmpeg applies in 16-bit colour; a
4K video takes about a tenth longer to make with looks than without.

**Film texture.** A colour table changes each point of the picture by its own colour only, so what
spreads or moves needs another way. The edge around bright lights (halation: on film, strong light
went through to the back and came back, mostly red) and the glow are worked out from the brightest
parts of the finished picture, in a small copy of it (blurring one costs a fraction of blurring the
4K picture), and added like light, so that they are as wide in the Preview as in 4K. The grain is new
in every frame, as coarse in 4K as in 1080p, clearest in the mid-tones, and leaves black and white
alone. All of it goes over the joined shots and under the titles. A 4K video takes about half as long
again to make with all three. In scenes full of detail, like fields and trees, the file is as large as it
gets without grain too, and part of the grain is lost in the compression.

Why no automatic matching of the colour between shots: it was tried and guessed wrong too often.
The colour temperature DJI drones record for every frame hardly shows in the picture, and judging
the light from the picture itself swings with what is in view (a lot of sky, a lot of field). So
Reelcut leaves it to you, with the slider for each shot.

**Flat footage (D-Log M).** The file's own colour labels call it normal colour, but DJI's record
inside the clip says which colour mode the camera was in (D-Log M, D-Log or D-Log2), so Reelcut
knows for certain. The conversion file isn't part of Reelcut, because it is DJI's: you choose it on
the first page, once for each camera, or say that you want the clips as filmed. The conversion comes
first, in 16-bit colour, so the AI, the brightness correction, the Preview and the looks all work on
normal colour. This was tested with made-up flat footage, not yet with clips from a drone. For flat
footage of other makers, choose its `.cube` file as the look instead.

**How large the file is.** An H.265 video in 4K takes up to about 60 Mbit/s at 60 frames a second and 40 at
30, which is what YouTube recommends: about 650 MB for a minute and a half at 60. Scenes with little
detail take less. In H.264 the same video is about twice as large. (Up to version 0.13.0 the graphics card's
own limit of about 31 Mbit/s held 4K back, and fields and trees lost some of their detail. The higher limit
takes no longer to make.)

**Clips on their side.** A camera held upright or upside down records the picture as always and
only marks the file, and players turn it by that mark. Reelcut reads the mark too: the stills the AI
looks at, the preview copies and the finished video are all the right way up. (Up to version 0.11.2
it didn't: such a shot lay on its side in the Preview, and a 4K video with one could not be made.)

**Cameras set to another time zone.** The shots go in the order they were filmed, by the time each camera noted in
its file. If the clock of one camera is set to another time zone, or it notes its time without saying which
zone it means, all its clips would come hours before or after the others. The file itself is dated by what
the camera's clock showed, so the two can be compared: where at least two of a camera's clips, and
half of them, are off by the same whole number of half hours, Reelcut puts the camera's times right (in its own
list only: the files aren't changed). An hour or less is left as it is, because the date of a file can be that much
off by itself after a change to or from summer time.

**When a video can't be made.** FFmpeg, which makes it, stops everything at the first error, so its
last words say nothing about the cause. Reelcut looks for that first error and tells it in plain
words where it can (a clip that isn't there, a damaged file, a full disk, too little memory on the
graphics card). The log of each failed video is kept in `%USERPROFILE%\.reelcut\logs`, the last five.
In 4K, up to about 17 shots at a time are read on an 8 GB graphics card; with more, the processor reads
the rest, and the video takes hardly longer.

**Reopening a video.** Next to "Reelcut 2026-12-10 14-05.mp4" Reelcut saves
"Reelcut 2026-12-10 14-05.reelcut", a small text file with the clips, every setting, and each
shot's start, end, tick, brightness and colour, plus a record of exactly what went into the video. Drop
the video (or that file) into the window, or use "Reopen a video Reelcut made…", and the edit
comes back as it was, in a few seconds when the AI has seen the clips before. If the clips'
folder was moved, Reelcut looks for them next to the `Output` folder. If the AI's moments have
changed since (other interests, a newer Reelcut), the shots that were in the video are kept
exactly as they were. Making the video again saves a new file; nothing is overwritten.
The edit that is open is saved the same way every few seconds, to `open-edit.reelcut` in Reelcut's own
folder, so a crash, an update or closing Reelcut loses nothing. Only one Reelcut is open at a time:
starting it again brings the open window to the front.

**Music and sound.** "Find free music…" asks the AI (shown three stills and what every shot
shows) which feel the music should have, from Bright, Uplifting, Calming, Epic and ten more, and
ranks the songs by that feel and by length, so a song doesn't have to start again. Two kinds are
offered, and Reelcut remembers which you looked at last:

- "Needs no credit": FreePD's songs (about 160 that suit a flying video) and about 970 from the Free
  Music Archive. FreePD's feels come from its categories and the mood pictures FreePD
  gave each song; the artists' songs get theirs from the words the artists used (the song's
  title counts most, then the album and the kinds of music it is listed under), with how lively
  the song sounds deciding between them (`tools\music_feels.py`). Every song's tempo was measured
  from its sound, so these are also ranked by a tempo that goes with the style. Of songs that suit
  equally well, those people download most come first, and no artist gets more than three of the
  eighteen places in the list. When the video is made, a note
  of where the music came from is saved as "… - music.txt" next to it, in case YouTube ever shows
  a claim on the music (it can happen even with public-domain music, when someone has wrongly
  registered it).
- "Needs a credit in the description": Free To Use's songs (1,306), Scott Buckley's (265), and
  incompetech's pieces that suit a flying video (about 800 of its 1,400; its list is kept for two weeks), also
  ranked by a tempo that goes with the style. Free To Use's feels come from the labels its people gave each
  song, Scott Buckley's from his own words about it. Songs with singing are left out.
  When the video is made, the credit the licence asks for is shown and saved as
  "… - music credit.txt" next to the video.

You can listen to each song, skip to any part of it on its timeline, change the feel, search, and use one: it is downloaded once (a few MB) into
`%USERPROFILE%\.reelcut\music`. "Your own…" uses any music file instead; "Other places" opens two websites whose music a program can't
fetch: StreamBeats (about 1,500 songs, no credit needed) and YouTube's own Audio Library.

The clips' own sound ("Sound from the clips"): "Only where someone speaks" keeps speech and leaves
out the wind and engine noise in between; "All of it, under the music" keeps everything, quietly
in shots in which nobody speaks and louder in the others. There all of a shot's own sound is as loud from
beginning to end, so that the water doesn't swell with every word: only the music moves. Shots from one and the same clip
that follow each other are as loud as the one in which the most is said, so that it doesn't drop away at the cut either. Either way the music
goes down by 9 dB where someone speaks (still clearly there), and nobody should notice that it does: it eases down over four
seconds, ready when the first word comes, and back up over six, evenly for the ear, and it only comes back up when
nobody speaks for 14 seconds. If someone speaks right at the beginning, it begins low. A cough, a grunt or a single word leaves
it as it is, and a few words lower it only part of the way. The shots' sound crossfades over the same dissolves as the picture, and
speech is brought to an even level, whatever the camera recorded.

Speech is found by Silero VAD, in the background as soon as a clip's small preview copy is made (a fifth of a second
a clip, remembered). Beside a rapid it hears nothing at all, though people can be heard calling there. Their voices are
found by the tones they are made of (`sound.calls`, half a second for a minute of sound): a stack of tones at even steps that
rises out of the noise and runs on for a third of a second, without a jump. A bird has one tone, bubbles jump about, and
an engine stays as it is. It was measured on 25 shots of a river against Mel-Band RoFormer, a large AI (464 MB) that takes voices
out of a recording: of the 64 calls that can be heard through the water it finds 52, and in four and a half minutes of sound
it takes 3.6 seconds of something else for a voice. The AI needs minutes for that on the processor, and what it finds
besides lies so far below the water that nobody would hear it, as the video has the clip's own sound, not a cleaned one.
Such calls lower the music; they aren't written down as text, where most of the words would be wrong.

**The sound of a single shot.** What you set for a shot counts from that even level: 100 % is as loud as the others,
from there down to silent or up to 400 % (12 dB). What would then be too loud for a file is eased down around
each peak instead of cut off, which would crackle. Turned up, or with "All of it" chosen for it, a shot isn't held under
the music like the rest; and the music makes less room for a voice that you turned down. A shot of which nothing
was heard (nobody speaks in it, or the clips' sound isn't used) is heard whole when you turn it up. The shot you click
plays as loud as you set it too, but never louder than it was filmed: what is above that is heard in the Preview.
There only the sound is made anew when nothing else has changed, which takes a second or two (the Preview's own pictures
are used again, as they are). Subtitles, the list of what is said and the timeline for Premiere Pro go by it as well.

**What is said, as text** (`reelcut\words.py`, `reelcut\saidtab.py`). The parts where the speech finder heard
a voice are given to Parakeet TDT 0.6B v3 (8-bit, about 30 seconds at a time: with more around a sentence it
hears better), run by ONNX Runtime on the processor, so the graphics card stays free for the other AI. On a
12-thread processor 11 minutes of sound took half a minute. It gives each word its time, so the list shows
just the words that are inside the shots. It can't be told the language, and now and then takes a mumble for
Russian: Greek and Cyrillic letters are ruled out unless Windows is set up for a language that uses them.
Also tried on real clips with English and Finnish mixed: Whisper large-v3-turbo (some 25 times as slow on the
processor, and it wrote things nobody said where there was only noise) and Canary 1B v2 (it has to be told
the language, and translates when told the wrong one).

**Subtitles** (`reelcut\subtitles.py`). The words inside the shots, at their places in the video, divided to be
read at a glance: two lines at most of 42 letters (30 in a tall or square video), at least a second on screen if
there is room and seven at most, and gone when the shot is. None where the clip's own sound isn't heard. In the
picture they are one stream of pictures laid over the video, however many there are, so they cost next to no
time (one second on top of 36 for 19 seconds of 4K). In a tall video they sit a fifth of the way up, clear of what
phones put over the bottom.

**Speed.** A shot's speed never changes its length in the video, only how much of its clip it
shows (its length times its speed). So the edit is fitted first as if every clip played as filmed
(the lengths, the cuts on the beat and the total stay as they were), and the speeds come after.
How fast the picture moves comes from the movement that steadying follows: the net movement over
a second (shake going back and forth cancels out), across and up and down, plus how fast the left
and right halves of the picture spread apart, which is what flying forward looks like. Slow
motion: where it typically moves a quarter of the picture's width a second or more, and only in
clips filmed at 50 frames a second or more (half speed then still has 25 or more); always half
speed. Speeding up: where it typically moves less than 3 % of the width a second, but does move
(a still view is left alone), and only where at least 90 % of the frames were followed reliably;
2 or 3 times as fast, the most that keeps it under about 8 % a second and its quickest moments
under 12 %. Whole steps, so the frames shown are evenly spaced (every 2nd or 3rd); 1.5 times would
show them unevenly and pans would judder. The faster shot takes its extra footage from around its
moment, towards the better footage, as far as its clip has it without running into another shot
or into a view the camera only carries on to; where there isn't enough, it plays as filmed. Slow
motion goes first, as it frees footage. By hand: any speed from 0.25 to 4, to a hundredth. It comes
before everything Reelcut chooses, and it is kept exactly: where the clip hasn't the footage for the
shot's length at that speed, the shot gets shorter, and the window says so; a shot whose start and end
you set yourself keeps them, so it gets longer or shorter by its speed. On the beat: where moving a cut onto a beat trimmed up to 10 % off a shot, the
shot plays that much faster and keeps its whole moment, if that footage is still free. Up to 10 %, and
at any speed you set yourself, the clip's sound follows the picture at the same pitch (ffmpeg's `atempo`, in steps
of at most a half or double: in one larger step it leaves bits of the sound out). A shot that Reelcut
itself slows down or speeds up more than that is silent, unless you turn its sound on. So a shot with 0.6 seconds of
speech or more in it keeps its speed, as long as the clips' own sound is used; with "All of it, under the music" so
does every shot that has sound (clips filmed at 100 or 120 fps only when someone speaks). Until a clip
has been listened to, it counts as having speech. Slow motion shows each frame twice rather
than blending them (blended frames look smeared), so a half-speed shot from a 60 fps clip moves
like 30 fps footage. The Preview is made from the 30 fps copies, so slow motion looks less smooth
there than in the video. The video gets the frame rate most of its shots were filmed at, but never
more than 60 frames a second, all that YouTube shows: clips filmed at 120 count as 60, and give
slow motion where every frame is new. Steadying and the held exposure follow the clip's own time, so they are
the same at any speed: real clips at half speed, at 2 times (steadied, exposure held) and at 3
times showed, frame by frame, the moment of the clip they should, the same as at normal speed.
`make_video.py` plays every shot as filmed.

Without the window, make the video from the picks: cut from the original clips, joined with dissolves, with music,
fading in and out. It goes to a new `Output` folder next to the clips; the clips are never changed.

```powershell
.venv\Scripts\python.exe tools\make_video.py "D:\Videos\Flight" --music "D:\Music\song.mp3"
```

Options: `--resolution 4k|1080p`, `--shape wide|tall|square`, `--title "..."`, `--subtitle "..."`,
`--end-text "..."`, `--codec hevc|h264`, `--transition 1` (seconds, 0 = cuts),
`--colour auto|hdr|normal` (auto = HDR when every shot is HLG), `--as-filmed` (don't even out the
brightness), `--no-hold` (leave the camera's exposure changes within shots as filmed),
`--no-steady` (leave shots that shake as filmed), `--look` (`natural`, `warm`, `vivid`, `teal_orange`,
`density`, `cinematic`, `moody`, `muted`, `neon` or your own `.cube` file; several with commas, each
with its own strength in per cent if you like: `--look warm,cinematic:60`), `--strength 70` (of the
looks that have none of their own), `--halation`, `--glow` and `--grain` (0 to 100),
`--brightness 0.3` (stops), `--contrast`, `--blacks`,
`--saturation`, `--warmth` and `--tint` (-100 to 100), `--log-lut` (the conversion file for D-Log M
clips), `--clip-sound speech|all|off` (the
clips' own sound), plus the same options as
`proof_of_picks.py`.

Tests (no clips or AI needed; they work in a throw-away folder, never in your own Reelcut folder):
`tools\test_picker.py`, `tools\test_render.py`, `tools\test_edit.py`,
`tools\test_by_hand.py` (changing shots by hand, and what the others do),
`tools\test_light.py`, `tools\test_project.py`, `tools\test_paths.py`, `tools\test_sound.py`,
`tools\test_library.py`, `tools\test_steady.py`, `tools\test_beats.py`, `tools\test_space.py`,
`tools\test_hold.py`, `tools\test_shape.py`, `tools\test_colour.py`, `tools\test_looks.py`,
`tools\test_film.py` (glow and grain: the video gets the same as the window shows),
`tools\test_as_set.py` (a shot plays in the window with what is set for it, also before and after),
`tools\test_speed.py`, `tools\test_turned.py` (clips filmed on their side, with small made-up clips),
`tools\test_player.py` (the player, the yellow bars and the length box, in a window nobody sees),
`tools\test_open_edit.py` (the open edit is never lost, with a stand-in for the AI),
`tools\test_undo.py` (every change taken back and brought again, the same way),
`tools\test_cutlist.py` (the timeline for Premiere Pro),
`tools\test_words.py` (writing down what is said, and the Speech tab), `tools\test_subtitles.py` (subtitles as a file
and in the picture), `tools\test_bigger.py` (the bigger picture, the full screen, a shot's speed chosen on its picture),
`tools\test_layout.py` (nothing in the window lies on something else or is cut off, on a wide screen or a laptop's, and it
opens as it was left),
`tools\test_place.py` (one stays at the same place when a shot is left out or changed, and a shot plays at just the speed
it was set to), `tools\test_more_clips.py` (other clips for an edit that has been begun, and what was changed in it by hand
stays), `tools\test_odd_clips.py` (files that are damaged, or a little out of the ordinary, and an AI engine that
goes away in the middle), `tools\test_talk.py` (people talking in clips filmed at 120 fps aren't silenced),
`tools\test_shot_sound.py` (the sound of a single shot, in the window, the Preview and the video),
`tools\test_frozen.py` (a picture that stands still is never picked, the Preview that plays by itself when the moments are
found, and the yellow bar that fills up),
`tools\test_song_length.py` (a video that matches its song, when shots are changed by hand),
`tools\test_start.py` (one window at a time, and a version that can't be loaded),
`tools\test_update.py` (automatic updates, against a web server on this PC
with a throw-away key, including the hidden install and roll-back scripts),
`tools\test_update_button.py` (the window's "Check for updates" and "Update now", the same way).
The window test drives the window unseen on a real folder and saves pictures of it (add
`--interests "..."` with the words the AI has looked at those clips for before, or it looks at them
again first, which takes a while). It works in your own Reelcut folder, where the AI and its answers are, and takes the
place of the edit you have open: set `REELCUT_HOME` to a copy of that folder to keep the two apart.

```powershell
.venv\Scripts\python.exe tools\test_window.py "D:\Videos\Flight" --music "D:\Music\song.mp3" --out pictures
```

### Building Reelcut.exe and the installer

`build.ps1` makes the program folder `dist\Reelcut\` (Reelcut.exe, built with PyInstaller, with
Ollama and FFmpeg from `runtime\` and the licence notices) and the installer
`dist\Reelcut-Setup-<version>.exe` (with [Inno Setup 6](https://jrsoftware.org/isinfo.php)). The
version is in `reelcut\version.py`. No installer is made of a program that can't start. With
`-Check` and a clip it also runs the built program's self-check (its own AI engine, FFmpeg, the
music lists, the speech finder, the player and a short test video):

```powershell
.\build.ps1 -Check "D:\Videos\Flight\clip.mp4"
```

The installer installs for the current Windows user only (no administrator rights), into
`%LOCALAPPDATA%\Programs\Reelcut`. The AI model is not in it: the program downloads it the first
time it starts, into `%USERPROFILE%\.reelcut`, which uninstalling leaves in place. Any copy of
Reelcut can check itself: `Reelcut.exe --self-check report.txt [clip]` writes one line per part.

### Releases and automatic updates

Each release carries the installer, `manifest.json` (its version, size and SHA-256 fingerprint) and
`manifest.json.sig`, the manifest's Ed25519 signature. An installed Reelcut (`reelcut\update.py`)
reads the manifest of the newest release, checks the signature against the public key in
`reelcut\version.py` and the downloaded installer against the fingerprint (once when it is
downloaded and again just before it runs), and installs it silently when Reelcut closes, after
copying the program folder to a backup in `%USERPROFILE%\.reelcut\updates` (without room for that,
the update waits). Then it asks the new version whether it can start (`Reelcut.exe --can-start` loads
everything and opens nothing). If it can't, or the installer failed, the backup is put back at once;
the same happens when it fails to start twice later on (`reelcut\start.py`, which needs nothing but
Python itself). Such a version is skipped from then on. Only a copy installed by the setup program
updates itself.

The secret half of the key is made once with `tools\release_key.py` and kept outside the
project, in `%USERPROFILE%\.reelcut-release\` (keep a copy somewhere safe: without it, installed
copies can't be updated automatically). To make a release: change the version in
`reelcut\version.py`, run `build.ps1`, then

```powershell
.venv\Scripts\python.exe tools\release.py --publish --notes "What is new"
```

which signs the manifest and, after asking, publishes all three files on GitHub.
