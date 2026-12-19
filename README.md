# Quran ayah splitter

Splits full-surah recitation audio into one file per ayah and writes word-by-word timings (`*_words.json`) using the correct Quran text.

Requirements: Python 3.10+, ffmpeg, `pip install -r requirements.txt`.

Usage:
- `python split_quran_test.py` : cut surahs into ayahs
- `python split_quran_test_word.py` : only create the words json files
- `python check_ayat.py` : rank doubtful ayahs

Audio files are not included in this repository.