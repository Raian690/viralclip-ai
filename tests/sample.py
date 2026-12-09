"""Make a synthetic 90-second test video (no speech): quiet, then a loud exciting section, then quiet.

    python -m tests.sample  my_sample.mp4
"""
import subprocess
import sys

LOUD_START, LOUD_END = 40, 70   # the "exciting" part of the sample


def make_sample(path, seconds=90):
    audio = (f"sin(2*PI*220*t)*if(between(t\\,{LOUD_START}\\,{LOUD_END})\\,"
             f"0.8*(0.55+0.45*sin(2*PI*3*t))\\,0.03)")
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc2=size=1280x720:rate=25:duration={seconds}",
        "-f", "lavfi", "-i", f"aevalsrc={audio}:s=44100:d={seconds}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
        str(path)], check=True)
    return path


def fake_transcript_backend(wav_path, duration, progress):
    """Stands in for Whisper in tests: bland talk everywhere, hooky talk during the loud section."""
    segments = []
    t = 1.0
    while t + 4 < duration:
        if LOUD_START <= t < LOUD_END:
            text = "Wait, this is the biggest secret nobody tells you! Why does it work?"
        else:
            text = "So today we are going over the regular schedule for next week."
        words = text.split()
        step = 3.6 / len(words)
        segments.append({
            "start": t, "end": t + 3.6, "text": text,
            "words": [{"start": t + i * step, "end": t + (i + 1) * step - 0.02, "word": w}
                      for i, w in enumerate(words)],
        })
        t += 4.0
    return segments


if __name__ == "__main__":
    print(make_sample(sys.argv[1] if len(sys.argv) > 1 else "sample.mp4"))
