# Security

Please report vulnerabilities privately to hello@mudbase.dev, not in public issues. Include what you found, how to reproduce it and the version or commit. We will reply within a few days, agree a fix and a disclosure date with you, and credit you unless you prefer otherwise.

The server is meant to sit behind a reverse proxy with TLS. It stores API keys only as SHA-256 digests and compares the admin key in constant time. GGUF files are parsed with bounds checks, but only load models you trust: a model file is code-like input.
