"""Run configuration: hyperparameters and the training-stage table.

The run's own environment variables (DATA_PATH, NUM_SCHEDULED_ITERATIONS, TRAIN_SEED) are read here.
The others: torchrun's RANK / LOCAL_RANK / WORLD_SIZE (distributed.py; train_gpt.py also reads
LOCAL_RANK), PYTORCH_ALLOC_CONF (set by train_gpt.py), and CUDA_HOME (perf/kernels/cross_entropy.py,
for the CE kernel's CUDA headers).

Provenance: the five-stage table (batch taper, batch-8 extension, seq 3072 under a 2560 attention
cap, 52 growth steps) is record #360's.
"""
import os
import uuid
from dataclasses import dataclass

@dataclass(slots=True)
class Hyperparameters:
    # data
    data_path = os.environ.get("DATA_PATH", ".")
    train_files: str = os.path.join(data_path, "data/fineweb10B/fineweb_train_*.bin") # input .bin to train on
    val_files: str = os.path.join(data_path, "data/fineweb10B/fineweb_val_*.bin") # input .bin to eval validation loss on
    val_tokens: int = 10485760 # how many tokens of validation data? it's important to keep this fixed for consistent comparisons
    # batch sizes
    val_batch_size: int = 4 * 64 * 1024 * 8
    # schedule: Track 2 Medium scaled ANVIL-2 + ButterflyRes
    num_scheduled_iterations: int = int(os.environ.get("NUM_SCHEDULED_ITERATIONS", "3000"))
    num_extension_iterations: int = int(os.environ.get("NUM_EXTENSION_ITERATIONS", "40"))
    # evaluation and logging
    run_id: str = f"{uuid.uuid4()}"
    val_loss_every: int = int(os.environ.get("VAL_LOSS_EVERY", "0"))
    save_checkpoint: bool = False
    run_evals: bool = False
    train_seed: int | None = int(os.environ["TRAIN_SEED"]) if "TRAIN_SEED" in os.environ else None

@dataclass(slots=True)
class TrainingStage:
    lr_mul: float
    batch_size: int
    window_sizes: tuple[int, int]  # (short, long) in block units
    mtp_weights_start: list[float]
    mtp_weights_end: list[float]
    train_max_seq_len: int
    prefix_weights: tuple[float, ...]
    duration: float | None = None


STAGE_DURATIONS = [0.12, 0.18, 0.70]
STAGE_DURATIONS = [d / sum(STAGE_DURATIONS) for d in STAGE_DURATIONS]
TAPER_DURATION = 0.06
SCHEDULE_GROWTH_STEPS = 0
SCHEDULE_GROWTH_STAGE = 2
BLOCK_SIZE = 128
VIRTUAL_SEQ_CAP = 2560
TAPER_BATCH_UNITS = 20
LR_COOLDOWN_FRAC = float(os.environ.get("LR_COOLDOWN_FRAC", "0.75"))
SPLIT_EMBED_STAGE = int(os.environ.get("SPLIT_EMBED_STAGE", "1"))
WS_POST_YARN_EXT = 27

STAGE_PRESET = os.environ.get("STAGE_PRESET", "default")
if STAGE_PRESET == "bs32":
    STAGE_DURATIONS = [0.08, 0.14, 0.78]
    STAGE_DURATIONS = [d / sum(STAGE_DURATIONS) for d in STAGE_DURATIONS]
    TAPER_DURATION = 0.06
    TAPER_BATCH_UNITS = 24
    TRAINING_STAGES = [
        TrainingStage(duration=STAGE_DURATIONS[0], train_max_seq_len=2048, batch_size=16 * 2048 * 8, window_sizes=(1, 3), lr_mul=1.0,
                      mtp_weights_start=[1.0, 0.5, 0.25], mtp_weights_end=[1.0, 0.5, 0.0], prefix_weights=(0.25,)),
        TrainingStage(duration=STAGE_DURATIONS[1], train_max_seq_len=2048, batch_size=24 * 2048 * 8, window_sizes=(3, 7), lr_mul=1.45,
                      mtp_weights_start=[1.0, 0.5], mtp_weights_end=[1.0, 0.0], prefix_weights=(0.20, 0.15, 0.10, 0.05)),
        TrainingStage(duration=STAGE_DURATIONS[2] - TAPER_DURATION, train_max_seq_len=3072, batch_size=32 * 2048 * 8, window_sizes=(8, 18), lr_mul=1.73,
                      mtp_weights_start=[1.0], mtp_weights_end=[1.0], prefix_weights=(0.0,)),
        TrainingStage(duration=TAPER_DURATION, train_max_seq_len=3072, batch_size=TAPER_BATCH_UNITS * 2048 * 8, window_sizes=(11, 22),
                      lr_mul=1.73 * (TAPER_BATCH_UNITS / 32) ** 0.5,
                      mtp_weights_start=[1.0], mtp_weights_end=[1.0], prefix_weights=(0.0,)),
        TrainingStage(train_max_seq_len=3072, batch_size=24 * 2048 * 8, window_sizes=(11, 27), lr_mul=1.0,
                      mtp_weights_start=[1.0], mtp_weights_end=[1.0], prefix_weights=(0.0,)),
    ]
else:
    TRAINING_STAGES = [
        TrainingStage(duration=STAGE_DURATIONS[0], train_max_seq_len=1024, batch_size=8 * 2048 * 8, window_sizes=(1, 3), lr_mul=1.0,
                      mtp_weights_start=[1.0, 0.5, 0.25], mtp_weights_end=[1.0, 0.5, 0.0], prefix_weights=(0.25,)),
        TrainingStage(duration=STAGE_DURATIONS[1], train_max_seq_len=2048, batch_size=16 * 2048 * 8, window_sizes=(3, 7), lr_mul=1.52,
                      mtp_weights_start=[1.0, 0.5], mtp_weights_end=[1.0, 0.0], prefix_weights=(0.20, 0.15, 0.10, 0.05)),
        TrainingStage(duration=STAGE_DURATIONS[2] - TAPER_DURATION, train_max_seq_len=3072, batch_size=24 * 2048 * 8, window_sizes=(6, 13), lr_mul=1.73,
                      mtp_weights_start=[1.0], mtp_weights_end=[1.0], prefix_weights=(0.0,)),
        TrainingStage(duration=TAPER_DURATION, train_max_seq_len=3072, batch_size=TAPER_BATCH_UNITS * 2048 * 8, window_sizes=(7, 15),
                      lr_mul=1.73 * (TAPER_BATCH_UNITS / 24) ** 0.5,
                      mtp_weights_start=[1.0], mtp_weights_end=[1.0], prefix_weights=(0.0,)),
        TrainingStage(train_max_seq_len=3072, batch_size=16 * 2048 * 8, window_sizes=(11, 22), lr_mul=1.0,
                      mtp_weights_start=[1.0], mtp_weights_end=[1.0], prefix_weights=(0.0,)),
    ]
assert VIRTUAL_SEQ_CAP % BLOCK_SIZE == 0
assert any(s.train_max_seq_len > VIRTUAL_SEQ_CAP for s in TRAINING_STAGES), "VIRTUAL_SEQ_CAP would be inert"
