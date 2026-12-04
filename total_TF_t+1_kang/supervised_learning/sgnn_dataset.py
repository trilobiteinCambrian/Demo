import torch
from torch_geometric.data import Dataset, Data
from load_and_preprocess_data import build_full_graph_from_data


class SGNNDataset(Dataset):
    def __init__(self, grid_info, node_info, edge_info, transform=None, case_ids=None):
        """
        Teacher forcing：按 (case, 训练时间步) 取样的单步图。
        case_ids 为 None 时使用全部 case；否则只保留这些 case。
        """
        super(SGNNDataset, self).__init__(root='', transform=transform)
        self.grid_info = grid_info
        self.node_info = node_info
        self.edge_info = edge_info
        self.num_case = grid_info["num_case"]
        if case_ids is None:
            self.case_ids = list(range(self.num_case))
        else:
            self.case_ids = [int(c) for c in case_ids]
            for c in self.case_ids:
                if c < 0 or c >= self.num_case:
                    raise ValueError(f"case_ids 超出范围: {c} (num_case={self.num_case})")
        self.num_train_time_step = grid_info["num_train_time_step"]
        if self.num_train_time_step < 1:
            raise ValueError("num_train_time_step 必须 >= 1")
        self.prod_well_mask = grid_info["prod_well_mask"]
        self.well_id = grid_info["well_id"]

    def len(self):
        return len(self.case_ids) * self.num_train_time_step

    def get(self, idx):
        case_idx = self.case_ids[idx // self.num_train_time_step]
        time_step = idx % self.num_train_time_step
        x, edge_attr, edge_index, y_prod, y_state, q_base = build_full_graph_from_data(
            node_info=self.node_info,
            edge_info=self.edge_info,
            case_idx=case_idx,
            time_step=time_step,
        )
        data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y_prod=y_prod,
            y_state=y_state,
            q_base=q_base,
            prod_well_mask=self.prod_well_mask,
            well_id=self.well_id,
            case_idx=torch.tensor([case_idx], dtype=torch.long),
            time_step=torch.tensor([time_step], dtype=torch.long),
        )
        if self.transform:
            data = self.transform(data)
        return data

    def __len__(self):
        return self.len()

    def __getitem__(self, idx):
        return self.get(idx)
