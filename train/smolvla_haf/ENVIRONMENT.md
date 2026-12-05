# SmolVLA training environment

Run training with `/home/ubuntu/cs577/smolvla-camera/.venv/bin/python` (CPython 3.12.3).
The local pins in `environment.lock.txt` include LeRobot 0.4.4 and Transformers 4.57.6.
A path file exposes the existing Isaac Sim environment after the local packages on
Python's search path. It supplies PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128,
h5py 3.16.0, and their native dependencies. The installed PyTorch and torchvision
versions are above LeRobot 0.4.4's declared bounds. The local checkpoint loader
and tokenizer were verified with this combination.

To recreate the venv on this host with the Isaac Sim environment present, run the
following commands from the training directory using a fresh `.venv` path:

```bash
python3 -m venv --without-pip .venv
printf '%s\n' /home/ubuntu/cs577/environment/isaacsim/lib/python3.12/site-packages \
  > .venv/lib/python3.12/site-packages/isaacsim-deps.pth
uv --no-cache pip install --python .venv/bin/python --no-deps -r environment.lock.txt
```

With `CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`, the
trainer's `load_base` strictly loaded 450,046,176 parameters from
`assets/smolvla_base` using the backbone config and processor in
`assets/smolvlm_processor`. The trainer's tokenizer returned 48 tokens for a sample
task prompt. The smoke test ran entirely on CPU.
