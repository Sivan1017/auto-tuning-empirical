import torch
from torch_geometric.data import Data
from torch_geometric.utils import subgraph


def dgl2pyg(dgl_graph):
    u, v = dgl_graph.edges()
    edge_index = torch.cat([u.unsqueeze(0), v.unsqueeze(0)], dim=0)
    text_idx = dgl_graph.ndata.pop('text_idx')
    other_node_feat = {k: v.view(v.shape[0], -1) for k, v in dgl_graph.ndata.items()}
    edge_feat = {k: v.view(v.shape[0], -1) for k, v in dgl_graph.edata.items()}

    data = Data(x=text_idx.unsqueeze(1), edge_index=edge_index, **other_node_feat, **edge_feat)
    return data


def remove_type_nodes(pyg_graph):
    mask = pyg_graph['type'].flatten() != 3
    return remove_nodes(pyg_graph, mask)


def remove_nodes(pyg_graph, subset, edge_attr=('flow', 'position'), node_attr=('x', 'type', 'function', 'block')):
    assert isinstance(pyg_graph, Data)
    edge_index = pyg_graph.edge_index
    edge_index, _, edge_mask = subgraph(subset, edge_index, relabel_nodes=True, num_nodes=pyg_graph.num_nodes, return_edge_mask=True)
    pyg_graph.edge_index = edge_index

    for attr in node_attr:
        pyg_graph[attr] = pyg_graph[attr][subset]
    for attr in edge_attr:
        pyg_graph[attr] = pyg_graph[attr][edge_mask]
    return pyg_graph


def remove_edges(pyg_graph, edge_ids_to_remove=None, edge_ids_to_keep=None,  edge_attr=()):
    if edge_ids_to_keep is not None:
        pyg_graph.edge_index = pyg_graph.edge_index[:, edge_ids_to_keep]
        for attr in edge_attr:
            pyg_graph[attr] = pyg_graph[attr][edge_ids_to_keep]
        if pyg_graph.edge_attr is not None:
            pyg_graph.edge_attr = pyg_graph.edge_attr[edge_ids_to_keep]
    else:
        raise NotImplementedError
    return pyg_graph


def get_blk_idx(graph):
    if graph.get("ordered_instr_idx", None) is not None:
        return
    flow_mask = graph['flow'].flatten() == 0
    instr_edges = graph.edge_index.T[flow_mask]
    num_block = graph['block'].max().item() + 1
    blk = graph['block'].flatten().tolist()
    block_edges = [[] for _ in range(num_block)]
    for ie in instr_edges:
        b0 = blk[ie[0]]
        b1 = blk[ie[1]]
        block_edges[b0].append(ie.tolist())
        if b0 != b1:
            block_edges[b1].append(ie.tolist())
    nodes = []
    pos = []
    func = graph['function'].flatten().tolist()
    for i, be in enumerate(block_edges):
        if len(be) == 0:
            continue
        thic = func[be[0][0]]
        for e in be:
            assert func[e[0]] == thic and func[e[1]] == thic
        ordered_nodes = order_block(be, blk, i)
        nodes.append(torch.tensor(ordered_nodes, dtype=torch.long))
        pos.append(torch.arange(len(ordered_nodes)))

    if nodes:
        nodes_ = torch.cat(nodes)
        pos_ = torch.cat(pos)
        graph['ordered_instr_idx0'] = nodes_
        graph['ordered_instr_idx'] = nodes_
        graph['blk_pos'] = pos_
    else:
        graph['ordered_instr_idx'] = torch.tensor([], dtype=torch.long)
        graph['ordered_instr_idx0'] = graph['ordered_instr_idx']
        graph['blk_pos'] = torch.tensor([], dtype=torch.long)


def order_block(blk_edges, idx2block, this_blk):
    assert isinstance(blk_edges, list)
    assert isinstance(idx2block, list)
    assert isinstance(this_blk, int)
    starts = set(e[0] for e in blk_edges)
    ends = set(e[1] for e in blk_edges)
    end_not_in_start = ends - starts
    start_not_in_end = starts - ends

    starters = []
    start_of_function = False
    for s in start_not_in_end:
        if idx2block[s] == this_blk:
            starter = s
            start_of_function = True
            break
        starters.extend([e[1] for e in blk_edges if e[0] == s])
    if len(starters) > 0:
        assert not start_of_function
        starters = set(starters)
        assert len(starters) == 1, f"{starters=}"
        starter = list(starters)[0]
    
    if not start_not_in_end:
        for e in blk_edges:
            if idx2block[e[0]] != this_blk and idx2block[e[1]] == this_blk:
                starter = e[1]
                break
    for e in blk_edges:
        if e[1] == starter and idx2block[e[0]] != this_blk:
            end_not_in_start.add(e[0])

    ordered_nodes = [starter]
    while True:
        end_node = ordered_nodes[-1]
        if end_node in end_not_in_start:
            if idx2block[end_node] != this_blk:
                ordered_nodes = ordered_nodes[:-1]
            break
        end_flag = False
        for e in blk_edges:
            if e[0] == end_node:
                if e[1] in ordered_nodes:
                    assert e[1] == starter
                    assert idx2block[e[0]] == this_blk
                    end_flag = True
                    break
                ordered_nodes.append(e[1])
                break
        if end_flag:
            break
    return ordered_nodes
