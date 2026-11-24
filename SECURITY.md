# Security

This project is private and pre-release. Until a public reporting channel exists, report a problem privately to the repository owner. Do not open a public issue.

## What the code does

- The demo server binds to 127.0.0.1, has no sign-in and must not be exposed to a network.
- Uploads are limited to 15 MB and 64 million pixels, and are not saved.
- Downloaded dataset files are checked against pinned SHA-256 hashes before they are decoded.
- `compare --run` sends test images to a hosted model. It runs only with that flag, a key from the environment and prices you supply.
- `model.pt` is loaded by PyTorch. Load model files only from sources you trust.
