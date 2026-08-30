"""url_agent — URL-to-tutorial-video pipeline (viewport walk).

Opens a URL in the user's default browser, records the screen while
walking the page top-to-bottom viewport-by-viewport, and hands a
scripted event log to `screen_tutor` for compositing (zoom-in +
tooltip overlays).

Tooltip text is supplied externally (see README.md #tooltip-seam);
this package does not generate captions.
"""
