from pathlib import Path

import whisper
from yt_dlp import YoutubeDL
from youtube_search import YoutubeSearch

from services.vector_db import get_connection, add_to_vector_db
from services.top_videos_filter import TopVideosFilter

class DBInitializer:        
    def __init__(self, query, model="base"):
        self._query = query
        self._max_search_results=3
        self._max_videos_to_process=2
        self._download_dir = "downloads"
        self._db = get_connection()
        self._top_videos_filter = TopVideosFilter(query)
        self._ydl_opts = {
            'format': 'bestaudio',
            'outtmpl': f'{self._download_dir}/%(title)s.%(ext)s',
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'mp3',
                'preferredquality': '48',
            }],
            'quiet': True
        }
        self._model = whisper.load_model(model)
        self._urls = None

    def get_videos(self):
        self._urls = self._search_youtube()
        print(f"Found {len(self._urls)} videos.")

        return len(self._urls)

    def download_and_transcribe(self, video_ind):
        url = self._urls[video_ind]

        print(f"Downloading video: {url}")
        audio_path = self._download_audio(url)
        print(f"Downloaded audio: {audio_path}")

        print(f"Transcribing audio: {audio_path}")
        transcript = self._transcribe_audio(audio_path)
        print("Transcript Preview:\n", transcript[:500], "...\n")

        self._top_videos_filter.add_video_transcript(transcript)

    def filter_top_videos(self):
        top_video_transcripts = self._top_videos_filter.get_top_video_transcripts(top_n=self._max_videos_to_process)
        
        add_to_vector_db(self._db, top_video_transcripts)

    def _search_youtube(self):    
        results = YoutubeSearch(self._query, max_results=self._max_search_results).to_dict()
        video_urls = [video['id'] for video in results if video.get('id')]
        return video_urls

    def _download_audio(self, url):
        Path(self._download_dir).mkdir(parents=True, exist_ok=True)

        with YoutubeDL(self._ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)

            filename = str(Path(ydl.prepare_filename(info)).with_suffix('.mp3'))
            return filename

    def _transcribe_audio(self, audio_path):
        result = self._model.transcribe(audio_path)
        return result["text"]