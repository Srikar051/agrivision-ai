# Run the tested Phase 1 build

The verified host was x86 WSL. Set up the Python environment using
requirements.txt and provision the runtime assets before disabling networking.

Extract the vision asset archive at the repository root and run
\`sha256sum -c docs/phase1-runtime-sha256.txt\`. The current setup also
uses the portable vision helper under
\`~/agrivision-multicrop-data/deployment\` and the configured ExecuTorch
runtime and Llama assets under \`~/agrivision-executorch\` by default.
Offline audio requires the local voice clips used by the app.

From the configured checkout, launch:

~~~bash
AGRIVISION_USE_FIELD_CANDIDATE=1 AGRIVISION_ENABLE_PESTS=1 \\
AGRIVISION_ENABLE_INTERNAL_LLAMA=1 HF_HUB_OFFLINE=1 \\
./.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8766
~~~

Open http://127.0.0.1:8766. See phase1-verification.md for the
network-isolated regression and the limits of the reported results.
