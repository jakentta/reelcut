REELCUT
Makes a highlight video from a folder of drone and action-camera clips. An AI that runs on your
own PC looks at the footage and keeps only the interesting parts: the moments you describe in
your own words. Everything happens on your own computer; nothing is uploaded.


WHAT IT NEEDS
- Windows 10 or 11 (64-bit)
- An NVIDIA graphics card with 8 GB or more of video memory (for example an RTX 3060 Ti)
- About 10 GB of free disk space for the program and the AI model


FIRST START
- The first time, Reelcut downloads the AI model (about 3 to 6 GB, once). The window shows how
  far it has got. After that it works without the internet.
- Drop the clips you want into the window (or a whole folder), describe what you find
  interesting, and press the button to look at them. A clip the AI has seen before is never
  looked at again.
- Check the picks, watch the quick Preview, then make the final video.


WHERE THINGS GO
- Your clips are only read: never changed or moved.
- The videos you make go into an "Output" folder next to the clips, each with its edit saved
  next to it (the .reelcut file). Drop the video or that file into the window to change it and
  make it again.
- The AI model, the stills, the AI's answers and the small preview copies are kept in the
  ".reelcut" folder in your user folder (%USERPROFILE%\.reelcut). "Free up space..." on the first
  page shows what they take and clears what can be made again.
- Uninstalling Reelcut leaves that folder (and the AI model in it), so installing again needs no
  new download. Delete the folder yourself to remove everything.


GOING ONLINE
Reelcut goes online only to download, once, the AI model and the small speech finder, when you
click "Find free music..." to read the music list and download the song you choose, and to look
for a new version of Reelcut (see below). Nothing about your clips is sent anywhere.


UPDATES
Reelcut looks for a new version on its GitHub page twice a day, downloads it in the background
and installs it when you close Reelcut. It installs only an update signed with Reelcut's own key.
If a new version can't start, the version before is put back. If Reelcut doesn't open at all
because the PC was switched off during an update, install it again: your edits and settings are
kept. To update by hand instead, untick "Update automatically" on the first page.


WHAT IS IN THIS FOLDER
- Reelcut.exe            the program
- _internal\             the parts the program is built from (Python, Qt and others)
- runtime\ollama\        Ollama, which runs the AI model on the graphics card
- runtime\ffmpeg\        FFmpeg, which reads and makes the videos
- THIRD-PARTY-NOTICES.txt  the licences of all of these


IF SOMETHING DOESN'T WORK
The logs are in %USERPROFILE%\.reelcut\logs (reelcut.log, ollama.log, render.log). When a
video can't be made, its own log is kept there too (failed-video and the time).
To check every part of this copy of Reelcut, open a command prompt in this folder and run:
    Reelcut.exe --self-check "%USERPROFILE%\Desktop\Reelcut check.txt"
It writes a short report to that file: each line says "ok" or what went wrong.


Reelcut is open source (MIT licence): https://github.com/jakentta/reelcut
