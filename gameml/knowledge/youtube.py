"""YouTube keyframe extraction + VLM description for knowledge building."""

import os
import time
import json
import logging
import base64
from typing import List, Optional, Dict, Callable

logger = logging.getLogger(__name__)

# Type for progress callbacks: (stage, detail_message, progress_0_to_1)
ProgressCallback = Optional[Callable[[str, str, float], None]]


class YouTubeKnowledge:
    """Extract knowledge from YouTube gameplay videos via keyframe + VLM analysis."""

    def __init__(
        self,
        profile_name: str,
        base_dir: str = "data",
        frame_interval_sec: int = 30,
        max_frames_per_video: int = 800,
    ):
        self.profile_name = profile_name
        self.base_dir = os.path.join(base_dir, profile_name, "youtube")
        self.frames_dir = os.path.join(self.base_dir, "frames")
        self.cache_dir = os.path.join(self.base_dir, "cache")
        self.frame_interval = frame_interval_sec
        self.max_frames = max_frames_per_video

        os.makedirs(self.frames_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)

    def process_video(
        self,
        url: str,
        progress_cb: ProgressCallback = None,
    ) -> List[str]:
        """Full pipeline: download → extract keyframes → VLM describe → return texts.

        Args:
            url: YouTube video URL.
            progress_cb: Optional (stage, detail, progress) callback.

        Returns:
            List of text descriptions (one per keyframe).
        """
        video_id = self._extract_video_id(url)
        video_cache_path = os.path.join(self.cache_dir, f"{video_id}.json")

        # Check if fully cached already
        if os.path.exists(video_cache_path):
            logger.info(f"Loading cached descriptions for {video_id}")
            with open(video_cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if progress_cb:
                progress_cb("youtube", f"Cached: {video_id} ({len(cached)} frames)", 1.0)
            return cached

        logger.info(f"Processing YouTube video: {url}")

        # Step 1: Download video
        if progress_cb:
            progress_cb("youtube_download", f"Downloading {video_id}...", 0.0)

        video_path = self._download_video(url, video_id)
        if not video_path:
            msg = f"Failed to download video: {url}"
            logger.error(msg)
            if progress_cb:
                progress_cb("youtube_error", msg, 0.0)
            return []

        # Step 2: Extract keyframes
        if progress_cb:
            progress_cb("youtube_frames", f"Extracting keyframes from {video_id}...", 0.1)

        frames = self._extract_keyframes(video_path, video_id)
        if not frames:
            msg = f"No keyframes extracted from {video_id}"
            logger.error(msg)
            if progress_cb:
                progress_cb("youtube_error", msg, 0.0)
            return []

        # Step 3: VLM describe each keyframe (with per-frame caching)
        descriptions = self._describe_frames(frames, video_id, progress_cb)

        # Save complete video cache
        with open(video_cache_path, "w", encoding="utf-8") as f:
            json.dump(descriptions, f, ensure_ascii=False, indent=2)

        # Cleanup video file (keep frames for potential re-processing)
        try:
            os.remove(video_path)
        except Exception:
            pass

        logger.info(f"Extracted {len(descriptions)} knowledge chunks from {video_id}")
        return descriptions

    def extract_frames_only(
        self,
        url: str,
        progress_cb: ProgressCallback = None,
    ) -> List[Dict]:
        """Download video and extract keyframes without VLM.

        Returns:
            List of frame dicts: {'path': str, 'timestamp_sec': float, 'index': int}
        """
        video_id = self._extract_video_id(url)

        # Check if frames already extracted
        video_frames_dir = os.path.join(self.frames_dir, video_id)
        if os.path.isdir(video_frames_dir) and os.listdir(video_frames_dir):
            frames = []
            for fname in sorted(os.listdir(video_frames_dir)):
                if fname.lower().endswith((".jpg", ".png")):
                    frames.append({"path": os.path.join(video_frames_dir, fname)})
            if frames:
                logger.info(f"Frames already extracted for {video_id}: {len(frames)} frames")
                if progress_cb:
                    progress_cb("youtube_frames", f"Cached: {video_id} ({len(frames)} frames)", 1.0)
                return frames

        if progress_cb:
            progress_cb("youtube_download", f"Downloading {video_id}...", 0.0)

        video_path = self._download_video(url, video_id)
        if not video_path:
            logger.error(f"Failed to download video: {url}")
            return []

        if progress_cb:
            progress_cb("youtube_frames", f"Extracting keyframes from {video_id}...", 0.5)

        frames = self._extract_keyframes(video_path, video_id)

        # Cleanup video file
        try:
            os.remove(video_path)
        except Exception:
            pass

        if progress_cb:
            progress_cb("youtube_frames", f"Extracted {len(frames)} frames from {video_id}", 1.0)

        return frames

    def extract_frames_batch(
        self,
        urls: List[str],
        progress_cb: ProgressCallback = None,
    ) -> int:
        """Extract frames from multiple videos without VLM.

        Returns:
            Total number of frames extracted.
        """
        total_frames = 0
        for i, url in enumerate(urls):
            try:
                def per_video_cb(stage, detail, p, _i=i):
                    if progress_cb:
                        overall = (_i + p) / len(urls)
                        progress_cb(stage, detail, overall)

                frames = self.extract_frames_only(url, progress_cb=per_video_cb)
                total_frames += len(frames)
            except Exception as e:
                logger.error(f"Failed to extract frames from {url}: {e}")
        return total_frames

    def process_videos(
        self,
        urls: List[str],
        progress_cb: ProgressCallback = None,
    ) -> List[str]:
        """Process multiple YouTube videos."""
        all_texts = []
        for i, url in enumerate(urls):
            try:
                def video_progress(stage, detail, p):
                    # Combine per-video progress into overall progress
                    overall = (i + p) / len(urls)
                    if progress_cb:
                        progress_cb(stage, detail, overall)

                texts = self.process_video(url, progress_cb=video_progress)
                all_texts.extend(texts)
            except Exception as e:
                logger.error(f"Failed to process {url}: {e}")
                if progress_cb:
                    progress_cb("youtube_error", f"Failed: {url} - {e}", i / len(urls))
        return all_texts

    def _extract_video_id(self, url: str) -> str:
        """Extract video ID from various YouTube URL formats."""
        import re
        patterns = [
            r'(?:v=|/v/|youtu\.be/)([a-zA-Z0-9_-]{11})',
            r'(?:embed/)([a-zA-Z0-9_-]{11})',
            r'(?:shorts/)([a-zA-Z0-9_-]{11})',
        ]
        for pat in patterns:
            m = re.search(pat, url)
            if m:
                return m.group(1)
        # Fallback: hash the URL
        import hashlib
        return hashlib.md5(url.encode()).hexdigest()[:11]

    @staticmethod
    def _find_yt_dlp_cmd() -> List[str]:
        """Find yt-dlp executable."""
        import shutil
        import sys

        found = shutil.which("yt-dlp")
        if found:
            return [found]

        # Windows pip user/system install locations
        if sys.platform == "win32":
            ver = f"Python{sys.version_info.major}{sys.version_info.minor}"
            candidates = [
                os.path.join(os.environ.get("APPDATA", ""), "Python", ver, "Scripts", "yt-dlp.exe"),
                os.path.join(os.path.dirname(sys.executable), "Scripts", "yt-dlp.exe"),
            ]
            for c in candidates:
                if os.path.exists(c):
                    return [c]

        # Fallback: python -m yt_dlp
        return [sys.executable, "-m", "yt_dlp"]

    def _get_cookies_path(self) -> Optional[str]:
        """Get path to cookies.txt if it exists."""
        cookies_path = os.path.join(os.path.dirname(self.base_dir), "cookies.txt")
        if os.path.exists(cookies_path):
            return cookies_path
        return None

    def _download_video(self, url: str, video_id: str) -> Optional[str]:
        """Download video using yt-dlp subprocess."""
        import subprocess

        output_path = os.path.join(self.base_dir, f"{video_id}.mp4")
        if os.path.exists(output_path):
            logger.info(f"Video already downloaded: {video_id}")
            return output_path

        # Check for other extensions too
        for ext in [".mp4", ".webm", ".mkv"]:
            alt = os.path.join(self.base_dir, f"{video_id}{ext}")
            if os.path.exists(alt):
                logger.info(f"Video already downloaded: {video_id} ({ext})")
                return alt

        cmd = self._find_yt_dlp_cmd()

        # Format: lowest quality with video for knowledge extraction
        cmd += [
            "-f", "worst[ext=mp4]/worst[vcodec!=none]/bestvideo[height<=480]/worst",
            "--merge-output-format", "mp4",
            "--no-playlist",
            "--newline",
            "--remote-components", "ejs:github",
            "-o", output_path,
        ]

        # Cookies
        cookies_path = self._get_cookies_path()
        if cookies_path:
            cmd += ["--cookies", cookies_path]
            logger.info(f"Using cookies file: {cookies_path}")

        cmd.append(url)

        logger.info(f"Downloading video: {video_id}")
        logger.info(f"yt-dlp cmd: {' '.join(cmd)}")
        try:
            # Ensure deno is in PATH for JS challenge solving
            env = os.environ.copy()
            deno_paths = [
                os.path.join(os.environ.get("LOCALAPPDATA", ""),
                             "Microsoft", "WinGet", "Packages"),
            ]
            for dp in deno_paths:
                if os.path.isdir(dp):
                    for d in os.listdir(dp):
                        if "Deno" in d:
                            env["PATH"] = os.path.join(dp, d) + os.pathsep + env.get("PATH", "")

            process = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, env=env,
            )
            for line in process.stdout:
                line = line.strip()
                if line:
                    if "ERROR" in line or "WARNING" in line:
                        logger.warning(f"yt-dlp: {line}")
                    else:
                        logger.debug(f"yt-dlp: {line}")
            process.wait()

            # Find the output file
            if os.path.exists(output_path):
                logger.info(f"Downloaded video: {video_id}")
                return output_path

            for ext in [".mp4", ".webm", ".mkv"]:
                alt = os.path.join(self.base_dir, f"{video_id}{ext}")
                if os.path.exists(alt):
                    logger.info(f"Downloaded video: {video_id} as {ext}")
                    return alt

            logger.error(f"Download failed (exit code: {process.returncode})")
        except Exception as e:
            logger.error(f"Download failed: {e}")

        return None

    def _extract_keyframes(self, video_path: str, video_id: str) -> List[Dict]:
        """Extract keyframes at regular intervals using cv2.

        Returns:
            List of dicts: {'path': str, 'timestamp_sec': float, 'index': int}
        """
        import cv2

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Cannot open video: {video_path}")
            return []

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = total_frames / fps
        frame_step = int(fps * self.frame_interval)

        video_frames_dir = os.path.join(self.frames_dir, video_id)
        os.makedirs(video_frames_dir, exist_ok=True)

        frames = []
        frame_idx = 0
        extracted = 0

        while extracted < self.max_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                break

            timestamp = frame_idx / fps
            fname = f"frame_{extracted:04d}_{int(timestamp)}s.jpg"
            fpath = os.path.join(video_frames_dir, fname)

            cv2.imwrite(fpath, frame)
            frames.append({
                "path": fpath,
                "timestamp_sec": timestamp,
                "index": extracted,
            })

            extracted += 1
            frame_idx += frame_step

        cap.release()
        logger.info(f"Extracted {len(frames)} keyframes from {video_id} "
                     f"(duration: {duration_sec:.0f}s)")
        return frames

    def _describe_frames(
        self,
        frames: List[Dict],
        video_id: str,
        progress_cb: ProgressCallback = None,
    ) -> List[str]:
        """Send keyframes to VLM for description, with per-frame caching."""
        # Per-frame cache directory
        frame_cache_dir = os.path.join(self.cache_dir, f"{video_id}_frames")
        os.makedirs(frame_cache_dir, exist_ok=True)

        descriptions = []
        total = len(frames)

        for i, frame_info in enumerate(frames):
            fpath = frame_info["path"]
            ts = frame_info["timestamp_sec"]
            idx = frame_info["index"]

            # Check per-frame cache
            frame_cache_path = os.path.join(frame_cache_dir, f"frame_{idx:04d}.txt")
            if os.path.exists(frame_cache_path):
                with open(frame_cache_path, "r", encoding="utf-8") as f:
                    text = f.read().strip()
                if text:
                    descriptions.append(text)
                    logger.debug(f"Loaded cached description for frame {idx}")
                    if progress_cb:
                        progress_cb(
                            "youtube_vlm",
                            f"[{video_id}] Frame {i+1}/{total} (cached)",
                            0.2 + 0.8 * (i + 1) / total,
                        )
                    continue

            # Read and encode image
            if not os.path.exists(fpath):
                logger.warning(f"Frame file missing: {fpath}")
                continue

            with open(fpath, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode("utf-8")

            prompt = (
                f"This is a screenshot from a gameplay video at timestamp {ts:.0f}s. "
                "Describe what is happening in this game scene in detail: "
                "what the player is doing, visible UI elements (health, inventory, map), "
                "enemies or NPCs present, the environment, and any strategic information "
                "that would help someone playing this game. "
                "Be specific and actionable."
            )

            if progress_cb:
                progress_cb(
                    "youtube_vlm",
                    f"[{video_id}] Describing frame {i+1}/{total} @ {ts:.0f}s...",
                    0.2 + 0.8 * i / total,
                )

            try:
                desc = self._call_vlm(img_b64, prompt)
                text = f"[Video {video_id} @ {ts:.0f}s] {desc}"
                descriptions.append(text)

                # Save per-frame cache
                with open(frame_cache_path, "w", encoding="utf-8") as f:
                    f.write(text)

                logger.debug(f"Described frame {idx} @ {ts:.0f}s")
            except Exception as e:
                logger.warning(f"VLM failed for frame {idx} @ {ts:.0f}s: {e}")
                if progress_cb:
                    progress_cb(
                        "youtube_vlm_error",
                        f"[{video_id}] VLM error frame {i+1}: {e}",
                        0.2 + 0.8 * i / total,
                    )

            # Rate limiting
            time.sleep(0.5)

        return descriptions

    def _call_vlm(self, image_b64: str, prompt: str) -> str:
        """Call vision LLM with an image via local claude CLI."""
        from gameml.utils.llm import call_vlm
        return call_vlm(image_b64, prompt)

    def get_cached_descriptions(self) -> List[str]:
        """Load all cached video descriptions."""
        texts = []
        if not os.path.exists(self.cache_dir):
            return texts
        for fname in os.listdir(self.cache_dir):
            if fname.endswith(".json"):
                path = os.path.join(self.cache_dir, fname)
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    texts.extend(data)
        return texts

    def get_resume_status(self, url: str) -> Dict:
        """Check processing status of a video URL for resume capability."""
        video_id = self._extract_video_id(url)
        video_cache = os.path.join(self.cache_dir, f"{video_id}.json")
        frame_cache_dir = os.path.join(self.cache_dir, f"{video_id}_frames")
        frames_dir = os.path.join(self.frames_dir, video_id)

        completed = os.path.exists(video_cache)
        cached_frames = 0
        total_frames = 0

        if os.path.exists(frame_cache_dir):
            cached_frames = len([f for f in os.listdir(frame_cache_dir) if f.endswith(".txt")])
        if os.path.exists(frames_dir):
            total_frames = len([f for f in os.listdir(frames_dir) if f.endswith(".jpg")])

        return {
            "video_id": video_id,
            "completed": completed,
            "cached_frames": cached_frames,
            "total_frames": total_frames,
        }
