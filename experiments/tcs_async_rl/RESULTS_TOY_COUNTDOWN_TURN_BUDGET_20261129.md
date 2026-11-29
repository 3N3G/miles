# Countdown thinking-turn screen

A16384-token turn solved48/64 fresh development questions, versus39/64 with8192 tokens. Both kept the same16384-token total trajectory budget. This is inference screening, not reinforcement learning.

The pinned Qwen3.5-4B policy used thinking, two positive tool demonstrations and the exact four-card arithmetic verifier. Both runs sampled one answer per question at temperature1 with full sampling support. Each band contained16 questions. The supplied evaluation sets stayed unused.

|Solving four-card subsets|8192-token turn|16384-token turn|
|---|---:|---:|
|Easy|16/16|16/16|
|4–7|12/16|13/16|
|2–3|7/16|12/16|
|1|4/16|7/16|

Fourteen questions changed from failure to success. Five changed from success to failure. Caps fell25→16/64. Mean response length increased6827→8099 tokens. Allocated runtime was474 versus432 seconds. This single run does not show that longer turns improve throughput.

A random newly solved question asked for7040 using four of[10,21,32,38,46,68,84,89,91,95]. The longer-turn answer eventually checked `10*32*(68-46)=7040`, after six invalid calls. The shorter-turn answer hit its cap after three invalid calls.

All64 rewards replay exactly. An independent arithmetic parser verified all48 successful expressions and matched them to actual model actions. The longer turn passed the recorded selection rule: at least four additional solves within1.25 times the original allocation duration. Fresh main configurations therefore use16384 tokens per turn. This one stochastic comparison has no training-seed replication.

[Verified traces and comparison](https://huggingface.co/datasets/3N3G/internalization-runs/tree/5eb7696e7f9a0a0fd6e84ea119cc6fe013e36829/miles/toy-cd-qwen35-4b-turn16k-probe-v1)
