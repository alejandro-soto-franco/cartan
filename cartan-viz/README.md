# cartan-viz

Dashboard video renderer for cartan `run_dir` outputs.

It renders a `run_dir/` (written by `cartan-maxwell`'s `maxwell_record`
example) as a time-synced MP4 or WebM video. The top panel is a PyVista 3D
surface with E-glyphs and the bottom panel is a rolling energy and flux plot.

## Usage

```
cartan-viz render <run_dir> [--quantity energy] [--fps 30] [--formats mp4,webm]
```

## Development

```
uv sync
uv run pytest -q
```
