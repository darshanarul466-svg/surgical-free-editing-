"""coderlab: Opus leads LoRA changes to Qwen2.5-Coder 0.5B, eight Haiku agents carry them out, code judges.

Read ../AGENTS.md first. Modules:
  data       MBPP and HumanEval, the four sets, the prompt formats, and the KodCode training pool
  execute    runs generated code against its tests in forked runners, with time and memory limits
  pool       one worker process per GPU, each with its own copy of the model
  jobs       one candidate's GPU work: train, write answers, measure losses
  spec       what Opus may set in a LoRA candidate, and the bounds code enforces
  backend_hf the real model on a GPU: generation, loss, a small hand-written LoRA, weight shifts
  backend_fake a stand-in model with no GPU, for testing the plumbing only
  team       the Opus and Haiku calls through the Claude Agent SDK, with each call's cost and tokens
  stream     writes the event file and sends it live to the Arch box
  experiment the baseline, the rounds, the judge and the fit verdict
"""
