from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple

import torch
from torch import Tensor
from torch_geometric.nn.inits import zeros


@dataclass(frozen=True)
class MemoryUpdate:
    """Batch of interactions used to update a memory module.

    Args:
        src (torch.Tensor): Source node IDs.
        dst (torch.Tensor): Destination node IDs.
        t (torch.Tensor): Interaction timestamps.
        raw_msg (torch.Tensor, optional): Raw edge messages. Required by TGN-style
            memories.
        src_emb (torch.Tensor, optional): Source node embeddings. Required by
            CTAN-style memories.
        dst_emb (torch.Tensor, optional): Destination node embeddings. Required by
            CTAN-style memories.
    """

    src: Tensor
    dst: Tensor
    t: Tensor
    raw_msg: Tensor | None = None
    src_emb: Tensor | None = None
    dst_emb: Tensor | None = None

    def require(self, *fields: str) -> None:
        missing = [name for name in fields if getattr(self, name) is None]
        if missing:
            raise ValueError(
                f'{type(self).__name__} is missing required field(s): {missing}'
            )


class MemoryModule(torch.nn.Module, ABC):
    """Abstract per-node memory for temporal graph models.

    Owns the shared memory buffers and lifecycle methods. Subclasses implement
    the model-specific update rule in :meth:`update_state`.

    Args:
        num_nodes (int): The number of nodes to save memories for.
        memory_dim (int): The hidden memory dimensionality.
        init_time (int): Timestamp written into ``last_update`` on reset.
    """

    memory: Tensor
    last_update: Tensor
    _assoc: Tensor

    def __init__(
        self,
        num_nodes: int,
        memory_dim: int,
        init_time: int = 0,
    ) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.memory_dim = memory_dim
        self.init_time = init_time

        self.register_buffer('memory', torch.zeros(num_nodes, memory_dim))
        self.register_buffer(
            'last_update', torch.full((num_nodes,), init_time, dtype=torch.long)
        )
        self.register_buffer('_assoc', torch.empty(num_nodes, dtype=torch.long))

    @property
    def device(self) -> torch.device:
        return self.memory.device

    def reset_parameters(self) -> None:
        self.reset_state()

    def reset_state(self) -> None:
        zeros(self.memory)
        self.last_update.fill_(self.init_time)

    def detach(self) -> None:
        self.memory.detach_()

    def forward(self, n_id: Tensor) -> Tuple[Tensor, Tensor]:
        return self.memory[n_id], self.last_update[n_id]

    @abstractmethod
    def update_state(self, update: MemoryUpdate) -> None:
        """Apply a batch of interactions to the stored memory."""
        raise NotImplementedError
