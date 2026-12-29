# UMI Checker

A Windows app that checks whether UMI gripper calibration videos are good enough to use.

## Install

You need Windows 10 or 11 (64-bit) and about 1.5 GB of free space while it installs. Nothing else, and no administrator rights.

1. Download `UMI-Checker-Setup.exe` from [the latest release](../../releases/latest).
2. Open it and press **Install**.
3. Open **UMI Checker** from the desktop or the Start menu.

Windows may say "Windows protected your PC", because the installer is not signed. If you got the file from this page, choose **More info**, then **Run anyway**. A company-managed computer may block it completely. Ask your IT team in that case.

## Use

1. Drop your original GoPro videos (`GX….MP4`) or their folder into the window. The SD card works too.
2. Press **Check videos** and wait 2 to 10 minutes.
3. Read the result. For a video that fails, the app says what to fix or film again.

Each camera needs two passing videos: one of the board and one of the blocks. If the camera was taken off its gripper after filming, film both again.

- Use the original files from the SD card. A video that was exported from the phone app or edited cannot be checked.
- `COULD NOT CHECK` is not a pass.
- The filming guide (English and Chinese) and the board to print are inside the app.
- Videos stay on your computer. The app only reads them and does not upload anything.

## Update or remove

To update, close the app and run the new installer. Past reports stay. To remove it, use Windows Settings, Apps, **UMI Checker**.

## For developers

- `umi-calibration-check/` is the company's checker, unchanged. It makes every decision. Do not change it, or any limit, to make a video pass.
- `src/` is the app, the installer and the uninstaller, in C#.
- `build.ps1` makes `dist/UMI-Checker-Setup.exe`. It needs [uv](https://docs.astral.sh/uv/).

## Open-source parts

The installer includes Python, NumPy, SciPy, OpenCV, PyAV, Apache Arrow, Pydantic, telemetry-parser and imageio-ffmpeg. Their licenses are in the installed `runtime` folder. [requirements.txt](requirements.txt) has the exact versions, and [PyPI](https://pypi.org) has their source.

It also includes an unmodified FFmpeg 9.0.2 program (the gyan.dev essentials build, which imageio-ffmpeg supplies). FFmpeg is licensed under the GNU GPL version 3. Its source is at [ffmpeg.org](https://ffmpeg.org/download.html) and the build is described at [gyan.dev](https://www.gyan.dev/ffmpeg/builds/).
