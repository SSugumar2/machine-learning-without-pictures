# Graph neural networks

- **Category**: Explaining models, AutoML and graph networks
- **Graphs used**: a network of nodes and links, listed as pairs.
- **Prerequisites**: [Matrices](../00-foundations/11-matrices.md), [Self-attention](../18-transformers-and-language-models/01-self-attention.md)
- **Code file**: [06-graph-neural-networks.py](../code/22-explaining-models-automl-and-graph-networks/06-graph-neural-networks.py)

## The idea in plain words

Some data is a **graph**: people and friendships, atoms and bonds, pages and links. A **graph neural network** learns about each node from its neighbours by **passing messages**: in each layer, every node gathers its neighbours' features, combines them with its own, and updates.

After one layer a node knows its neighbours; after two, its neighbours' neighbours.

- **GCN**, graph convolutional network: a weighted average of the node and its neighbours, weighted by how many links each has.
- **GraphSAGE:** the node's own features plus the **mean** of its neighbours', each with its own weight.
- **GAT**, graph attention network: the node decides how much to listen to each neighbour, with attention.

## The example we will use

Five nodes, numbered 0 to 4, with links 0-1, 0-2, 1-2, 2-3 and 3-4. So 0, 1 and 2 form a triangle, and a tail runs 2 to 3 to 4.

Each node has one feature: **1, 2, 0, 3, 1** for nodes 0 to 4.

## The equation, piece by piece

```
GCN:        h_i' = relu( sum over j in N(i) and i itself of  h_j / sqrt(d_i * d_j)  times W )
GraphSAGE:  h_i' = W_self * h_i + W_neigh * mean of h_j over neighbours
GAT:        e_ij = leaky_relu(a_self * h_i + a_neigh * h_j)
            share_ij = softmax over j of e_ij
            h_i' = sum over j of share_ij * h_j
```

- **N(i)**: the neighbours of i. **d_i**: number of links of i plus 1, counting itself.

## The derivation

Why GCN divides by sqrt(d_i d_j): plain adding would make busy nodes' values grow huge. Dividing by the node's own degree alone would ignore that a busy neighbour's message is spread among many nodes. Dividing by the square root of both is a symmetric middle way. Written as tables: D^(-1/2) (A + I) D^(-1/2) H W.

## Walkthrough with numbers

### Neighbours

Node 0: 1, 2. Node 1: 0, 2. Node 2: 0, 1, 3. Node 3: 2, 4. Node 4: 3.

Mean of the neighbours' features: **1, 0.5, 2, 0.5, 3**.

### GCN

Degrees with self loops: **3, 3, 4, 3, 2**.

Node 2's row of the weighting table, for nodes 0 to 4: **0.2887, 0.2887, 0.25, 0.2887, 0**. For example, node 0's weight is 1 / sqrt(4 times 3).

Node 2's new value: 1 times 0.2887 + 2 times 0.2887 + 0 times 0.25 + 3 times 0.2887 = **1.7321**.

With W = (1, 0.5), producing two features, every node's output: **1, 0.5; 1, 0.5; 1.7321, 0.866; 1.4082, 0.7041; 1.7247, 0.8624**.

networkx's normalised Laplacian confirms the weighting for the graph without self loops.

### GraphSAGE

Own feature times 1 plus neighbour mean times 0.5: **1.5, 2.25, 1, 3.25, 2.5**.

### GAT, for node 2

With a_self 0.2 and a_neigh 1, node 2 scores itself and neighbours 0, 1, 3 at **0, 1, 2, 3**.

Shares: **0.0321, 0.0871, 0.2369, 0.6439**. Node 2 listens mostly to node 3. New value: **2.4927**.

### Reach

From node 0, after 1, 2 and 3 layers: **3, 4, 5** nodes, counting itself.

## The code

```python
Ahat = np.diag(d ** -0.5) @ At @ np.diag(d ** -0.5)
out = np.maximum(0, Ahat @ H @ W)
```

With PyTorch Geometric: `GCNConv`, `SAGEConv` and `GATConv` layers, given the features and a list of links. Not run here.

## What the sighted picture shows

A drawing of circles joined by lines, with arrows flowing along the lines towards one highlighted node, and colours spreading through the graph layer by layer.

## When it goes wrong

- **Over-smoothing:** with many layers, every node's value becomes the same.
- **Very busy nodes** dominate; GraphSAGE samples a fixed number of neighbours.
- **Distant information** needs many layers, which brings over-smoothing.

## The most important line

```python
out = np.maximum(0, Ahat @ H @ W)
```

Every node becomes a weighted blend of itself and its neighbours.

## Mental model to keep

### As a picture

A village where each evening everyone shares news with their neighbours. After one evening you know your neighbours' news; after two, theirs too.

### As a rule, without a picture

Each layer: gather from neighbours, combine with self, transform, apply ReLU. GCN: weights 1 / sqrt(d_i d_j). GraphSAGE: self plus mean. GAT: attention shares. k layers reach k links away.

## If you get confused, explore it by touch

Tie five pieces of string between five buttons as in the example. Starting at button 0, feel along one string to reach neighbours, then along a second to reach theirs.

## Check yourself

1. A node's neighbours have features 2, 4 and 6. What is their mean?
2. Two nodes each with degree 2, counting self, and a feature of 4 at the neighbour. What does GCN pass along?
3. What happens with too many layers?

### Answers

1. 4.
2. 4 / sqrt(2 times 2) = 2.
3. Over-smoothing: nodes all become alike.

## Try next

- [How to read these walkthroughs](../00-foundations/01-how-to-read-these-walkthroughs.md), to revisit the method from the start.
