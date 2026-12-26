# OpenSubtitles

Translate one subtitle line. The source text is behind a tool, and the answer
must equal the reference translation, so a different but correct translation
counts as wrong.

The rows come from the OPUS v2018 archive of the language pair, not from the
Hugging Face dataset of the same name. The dataset card gives the license as
`unknown`, and other rights may apply to subtitles. Review the
[OPUS terms](https://opus.nlpl.eu/legacy/OpenSubtitles-v2018.php) before use,
see the
[third-party notices](../../../../THIRD_PARTY_NOTICES.md#dataset-integrations).

Options: `config` is the language pair (default `en-hi`), `direction` is
`forward` or `reverse`, `max_rows` defaults to 50; also `score_kind`,
`timeout_s` and `retries`.
