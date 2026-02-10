import os
import torch
import torch.distributed as dist

class ProcessGroupManager:
    def __init__(self, tp_size, dp_size):
        self.global_rank = dist.get_rank()  #Gives rank based on total gpu's on singe or multi-node setup. (0 to 16, 2 nodes, 8 gpu each)
        self.world_size = dist.get_world_size()
        self.local_rank = int(os.environ.get("LOCAL_RANK", self.global_rank % self.world_size))
        
        assert self.world_size == tp_size  * dp_size, f"World size ({self.world_size}) != TP ({tp_size}) * DP ({dp_size})"

        self.grid = torch.arange(self.world_size).view(dp_size, tp_size)  # DP * TP grid
        # Find the position of the current process in the grid
        self.dp_rank, self.tp_rank = (self.grid == self.global_rank).nonzero().flatten().tolist()

        # Process group creation - Update indexing to match new grid order
        self.tp_group = dist.new_subgroups_by_enumeration([self.grid[d, :].tolist() for d in range(dp_size)])[0]
        self.dp_group = dist.new_subgroups_by_enumeration([self.grid[:, t].tolist() for t in range(tp_size)])[0]

        self.world_group = dist.group.WORLD
        
        # Update group IDs with new grid ordering
        self.tp_group_ids = self.grid[self.dp_rank, :].tolist()
        self.dp_group_ids = self.grid[:, self.tp_rank].tolist()

        # Tensor parallelism
        self.tp_world_size = dist.get_world_size(group=self.tp_group)
        self.tp_first_rank = self.tp_group_ids[0]
        self.tp_last_rank = self.tp_group_ids[-1]

        # Data parallelism
        self.dp_world_size = dist.get_world_size(group=self.dp_group)
        self.dp_first_rank = self.dp_group_ids[0]
        self.dp_last_rank = self.dp_group_ids[-1]
        
    def __str__(self):
        return f"TP({self.tp_world_size})-DP({self.dp_world_size})-Rank({self.global_rank})"

def setup_process_group_manager(tp_size, dp_size):
    global process_group_manager
    process_group_manager = ProcessGroupManager(tp_size, dp_size)