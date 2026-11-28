AxleGuard website redesign preview

This package is based on the published `pages` branch as of 2026-11-28.
The redesign updates visual tokens, responsive rules, keyboard focus and mobile-friendly controls, and adds three clearly marked extension slots in index.html.
Existing model and inference code is unchanged. The slots are placeholders only; they do not claim those features are implemented.

To preview locally, open index.html in a browser. For file-based inference assets that require fetch(), serve this folder with a local static HTTP server.

Future edits: add new UI modules inside the section with class `extension`; each slot has a `data-module-slot` key for clear code targeting.
