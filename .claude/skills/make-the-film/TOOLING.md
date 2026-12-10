# Tooling: facts about means

Reached from `SKILL.md` when you can name what you need. Everything here is about how to make a part, and none of it is a reason to change what the film is.

## Hardware and cloud GPUs

A strong local or cloud GPU (such as a Linux NVIDIA L4, A100, H100, or workstation GPU) makes a large practical difference — not just on the final render, but because fast frame times buy more passes in step 4. Shaders, signed-distance-field geometry, volumetric fur or clouds, fluid simulations, and multi-sample motion blur run orders of magnitude faster on GPU than CPU. If you are on a CPU-only machine and cannot move to a GPU box, pick lighter 2D, vector, or pixel renderers that still let you iterate quickly rather than spending the run on one slow pass.

## Bringing in a heavier means

1. **See what really runs.** A headless graphics context often opens on a software renderer even when a GPU is installed. Print the renderer or device string before you trust a speed.
2. **Proof one shot.** Render only the moment you need, from the same timing as the workprint, and put it beside the workprint frame at the same time. Keep the new route if it answers your question.
3. **Cost it.** Time a short stretch that includes the part's most expensive frames, scale it to the frames the part needs, and allow for other jobs on the machine. If the full route cannot finish, use a cheaper setting of it, or keep the workprint's route for that part.
4. **Look at the seams.** Two renderers in one film differ in scale, edges and colour. Look at the frames on both sides of every place the route changes.
5. **Conform and check again.** Swap the part into the cut, then repeat the delivery checks on the delivered file.

## Tested facts

Measured on headless Linux NVIDIA machines. Where the person has given you facts about the machine you are on, use those as the newer source.

- **GPU for headless OpenGL.** On headless Linux NVIDIA containers, the default EGL context can fall back to the CPU renderer (`llvmpipe`) even when `nvidia-smi` shows the GPU. Write a vendor file containing `{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}`, then set `__EGL_VENDOR_LIBRARY_FILENAMES` to that file's absolute path and prepend the NVIDIA library directory to `LD_LIBRARY_PATH` (`/usr/lib64-nvidia` on Google Colab). One reference 1080p scene took 0.39 ms a frame on the GPU and 66 ms on the CPU renderer.
- **Encoded sound peaks higher than its source.** A film's AAC track can exceed the peak of the WAV it came from. Measure the delivered file.
- **A sharp still hides motion faults.** Doubled edges from too few shutter samples show only in fast motion at delivery size.
- **A shader input that is declared and never read can be compiled away.** Binding it by name then fails. Read it in the shader.

## Tested commands

- Frames to a film: pipe raw RGB frames into `ffmpeg` (use `h264_nvenc` on GPUs with NVENC such as T4, L4, or G4 RTX PRO 6000, and `libx264` on CPU or compute-only GPUs such as A100 or H100) and set the colour tags.
- Describe a file: `ffprobe -v error -show_streams -show_format film.mp4`
- Decode check, silent when clean: `ffmpeg -v error -xerror -i film.mp4 -map 0:v:0 -map 0:a:0 -f null -`
- New sound on a finished picture: `ffmpeg -i film.mp4 -i score.wav -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac new.mp4`
- Loudness and true peak: `ffmpeg -hide_banner -nostats -i film.mp4 -map 0:a:0 -af ebur128=peak=true -f null -`
- Paginated sheets across a full clip (30 tiles per sheet at 2 fps): `ffmpeg -i film.mp4 -vf "fps=2,scale=480:-1,tile=6x5" sheet-%03d.png`

## Sound you cannot hear

Most agents cannot play audio back to themselves. Measure levels on the delivered sound and compare its cue times with the picture's events. That shows the cues land and the levels are safe. It cannot tell you whether an impact feels right or one sound masks another, so report balance and feel as unheard.
