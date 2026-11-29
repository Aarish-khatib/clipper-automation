"""clippergod — local, fully-offline clipping pipeline.

Package layout (see PROJECT-SPEC.md at the project root):

    paths        path resolution (everything derives from here)
    settings     config/settings.yaml -> validated dataclasses
    logs         rotating file logs
    db           SQLite persistence + job queue
    permissions  creators.yaml permission gate (never guess rights)
    discover     find recent long-form sources (yt-dlp)
    download     fetch source media / audio
    analyze      faster-whisper transcription + audio features
    highlights   moment detection, scoring, dedup
    copywriter   clip description + platform-specific copy
    render       vertical reframe + burned captions + loudness
    verify       file / metadata quality gates
    export       atomic publish into the platform folders
    pipeline     one end-to-end run
    scheduler    recurring runs
    report       daily reports + index
    cli          single entry point
"""
__version__ = "1.0.0"
