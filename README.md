## decentralized knowledge sharing between ESP32 robots

Two ESP32 robots share a tiny neural encoder but each one knows **different classes**.
When a robot sees something it can't recognise, it broadcasts the embedding over
ESP-NOW and the peer that knows the class answers. No central computer is involved.

**Tested on two ESP32-WROOM-32D boards.**

## How it works
- **Shared pre-trained encoder:** an 8→16→16 MLP, identical on every robot so their embeddings live in the same space. It ships ready in `include/model_data.h`; rerunning `training/train_model.py` is optional.
- **Per-robot specialization:** each robot is specialized with its own dataset, as cosine-similarity prototypes and thresholds for the classes it owns. Its firmware contains nothing about the other classes.
- **Protocol:** 81-byte ESP-NOW packets, request/boot IDs, timeout with 2 retries. A robot keeps working alone if its peer drops and resumes cooperation when the peer is back.
- **Boot self-test:** the firmware checks that its encoder reproduces the Python output exactly.
- **Metrics:** correct and wrong answers (local and remote), timeouts, round-trip time.

## Limitations
- The input data is **synthetic**. This validates the collaboration mechanism, not recognition of real environments.
- Both robots use the same encoder. Truly heterogeneous robots would need latent-space alignment.
- Knowledge learned from a peer is not stored yet. That is the next step.

