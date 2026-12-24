
import torch
from torch_geometric.data import Data
from torch_geometric.loader import LinkNeighborLoader

print("=" * 65)
print("FRAUDSHIELD AI - TEMPORAL NEIGHBOR SAMPLING TEST")
print("=" * 65)

# Synthetic graph with historical, same-step and future edges.
edge_index = torch.tensor([
    [0, 3, 4, 5, 1, 1, 1],
    [1, 1, 1, 2, 6, 7, 8],
], dtype=torch.long)

edge_steps = torch.tensor(
    [3, 4, 5, 2, 1, 4, 6],
    dtype=torch.long,
)

# Encode historical events at 2*step.
edge_time = 2 * edge_steps

data = Data(
    x=torch.ones((9, 4), dtype=torch.float32),
    edge_index=edge_index,
    edge_time=edge_time,
    num_nodes=9,
)

# Predict transaction 2 -> 1 at simulation step 4.
target_step = 4

# A cutoff between step 3 and step 4.
# This excludes same-step transactions even when the
# sampler permits neighbors with time <= cutoff.
target_time = 2 * target_step - 1

target_edge_index = torch.tensor([
    [2],
    [1],
], dtype=torch.long)

loader = LinkNeighborLoader(
    data=data,
    num_neighbors=[-1],
    edge_label_index=target_edge_index,
    edge_label=torch.tensor([1.0]),
    edge_label_time=torch.tensor([target_time]),
    time_attr="edge_time",
    temporal_strategy="uniform",
    batch_size=1,
    shuffle=False,
    num_workers=0,
    filter_per_worker=False,
)

batch = next(iter(loader))

sampled_times = batch.edge_time
sampled_steps = sampled_times // 2

print("\nTARGET TRANSACTION")
print("Sender node: 2")
print("Receiver node: 1")
print("Simulation step:", target_step)

print("\nSAMPLING RESULTS")
print("Encoded cutoff:", target_time)
print("Sampled edge times:", sampled_times.tolist())
print("Sampled simulation steps:", sampled_steps.tolist())

if sampled_times.numel() == 0:
    raise RuntimeError("No historical edges were sampled.")

if not torch.all(sampled_times < target_time):
    raise RuntimeError(
        "TEMPORAL LEAKAGE: same-step or future edge sampled."
    )

if not torch.all(sampled_steps < target_step):
    raise RuntimeError(
        "TEMPORAL LEAKAGE: invalid simulation step sampled."
    )

print("\nCHECKS")
print("Historical edges sampled: PASS")
print("Same-step edges excluded: PASS")
print("Future edges excluded: PASS")

print("\nTEMPORAL NEIGHBOR SAMPLING TEST PASSED")