# audio-TTS

Shared static Neural TTS MP3 CDN repository for **MyEnglish** and sibling language learning apps.
Every audio file is content-addressed by deterministic SHA-1 (first 16 hex chars) of the normalized text:

- `en/<sha1_16>.mp3`: English word / sentence MP3 (Piper Neural TTS, `32k` mono MP3)
- `index.json`: Compact lookup manifest listing all available `<lang>/<hash16>` entries so clients know instantly whether a phrase can be served from CDN without probing `404`s.

## Adding New Material & Auto-Sync

Whenever new vocabulary, flashcards, grammar items, or sentences are added to any app:

1. Extract cleaned text entries into a JSON array of strings (or `{ "text": "...", "lang": "en" }`).
2. Run `python3 scripts/sync_audio.py --input corpus.json --lang en`.
   - Already-existing `<hash16>.mp3` files are automatically skipped.
   - Only new/missing texts are synthesized using Piper Neural TTS (`Rp 0` API cost).
   - `index.json` is rebuilt automatically.
3. Commit and push to `main`.

## Hosting Options

- **Vercel (Recommended if repo stays Private):** Deploy `iMynn99/audio-TTS` on Vercel (e.g. `audio.imin.my.id`). `vercel.json` enables CORS (`*`) and 1-year immutable edge caching for `/en/*`.
- **GitHub Public + jsDelivr / GitHub Pages:** If set to Public, files are also directly reachable at `https://cdn.jsdelivr.net/gh/iMynn99/audio-TTS@main/en/<hash16>.mp3`.
