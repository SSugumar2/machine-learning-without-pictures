# Networks and their centralities

- **Category**: Recommendation and networks
- **Graphs used**: networks, given as lists of who is linked to whom.
- **Prerequisites**: [Eigenvalues and eigenvectors](../00-foundations/12-eigenvalues-and-eigenvectors.md)
- **Code file**: [04-networks-and-their-centralities.py](../code/10-recommendation-and-networks/04-networks-and-their-centralities.py)

## The idea in plain words

A **network**, also called a graph, is a set of **nodes**, such as people, joined by **links**, also called edges, such as friendships. Networks describe friends, roads, web pages, and the parts of a machine.

- In an **undirected** network, links go both ways: friendship.
- In a **directed** network, links have a direction: "Asha follows Ben" does not mean Ben follows Asha.

**Centrality** measures how important a node is. There are several kinds, because "important" has several meanings:

- **Degree:** how many links.
- **Closeness:** how near to everyone else.
- **Betweenness:** how often it lies on the shortest paths between others.
- **Eigenvector:** how many links to other important nodes.

## The example we will use

Six friends and their links:

- Asha with Ben, Asha with Chitra, Ben with Chitra: a triangle.
- Chitra with Dev: the bridge.
- Dev with Esha, Esha with Farid, Dev with Farid: another triangle.

Asha, Ben and Chitra are a close group; Dev, Esha and Farid another; Chitra and Dev join them.

## The equation, piece by piece

With n nodes:

```
degree centrality      = links / (n - 1)
closeness centrality   = (n - 1) / sum of hops to everyone else
betweenness centrality = sum over pairs s, t of (shortest paths through v / all shortest paths from s to t),
                         divided by the number of pairs not including v
eigenvector centrality = x_v proportional to the sum of x over v's neighbours
```

- **Hops** count the links along the shortest path.
- For eigenvector centrality, x is the eigenvector of the link table with the largest eigenvalue. It is found by repeating: give each node the sum of its neighbours' scores, then rescale.

## The derivation

Why repeating "sum of neighbours" gives the eigenvector:

1. Write the link table as A: A_vw is 1 if v and w are linked.
2. One round turns the scores x into A x.
3. After many rounds, x becomes A^k x. As in [Eigenvalues and eigenvectors](../00-foundations/12-eigenvalues-and-eigenvectors.md), the part along the eigenvector with the largest eigenvalue grows fastest and takes over.
4. So the scores settle on that eigenvector: each node's score is proportional to the sum of its neighbours' scores.

## Walkthrough with numbers

### Degree

Friends: Asha 2, Ben 2, Chitra 3, Dev 3, Esha 2, Farid 2.

Divided by 5: **0.4, 0.4, 0.6, 0.6, 0.4 and 0.4**.

### Closeness

Hops from Asha: Ben 1, Chitra 1, Dev 2, Esha 3, Farid 3. Total 10. Closeness: 5 / 10 = **0.5**.

All six: **0.5, 0.5, 0.714, 0.714, 0.5 and 0.5**. Chitra and Dev can reach everyone fastest.

### Betweenness

From Asha to Farid, the only shortest path is Asha, Chitra, Dev, Farid.

Chitra lies on the shortest paths of **6** pairs: those joining Asha or Ben with Dev, Esha or Farid, 2 times 3. Dev, likewise, lies on 6: those joining Esha or Farid with Asha, Ben or Chitra. Nobody else is on any path between others.

Divided by the 10 pairs that do not include them: Chitra and Dev **0.6**, everyone else **0**.

Remove Chitra or Dev, and the network falls into two parts. Betweenness finds such **brokers**.

### Eigenvector

After the first round, each person's score is their number of friends: 2, 2, 3, 3, 2, 2. After many rounds and rescaling to length 1: **0.354, 0.354, 0.5, 0.5, 0.354 and 0.354**.

The networkx library gives the same closeness, betweenness and eigenvector values.

### A directed network

Asha follows Ben and Chitra, Ben follows Chitra, and Dev follows Chitra.

- Chitra: **3** links in, **0** out. Popular.
- Asha: **0** in, **2** out.

In a directed network, links in and links out are counted separately: in-degree and out-degree.

## The code

```python
def hops(src):
    dist, frontier = {src: 0}, [src]
    while frontier:
        nxt = []
        for p in frontier:
            for q in sorted(nbr[p]):
                if q not in dist:
                    dist[q] = dist[p] + 1
                    nxt.append(q)
        frontier = nxt
    return dist


def all_shortest(s, t):
    paths = [[s]]
    d = hops(s)[t]
    for _ in range(d):
        paths = [p + [q] for p in paths for q in sorted(nbr[p[-1]]) if hops(q)[t] == d - len(p)]
    return paths


def betweenness(v):
    total = 0.0
    for i, s in enumerate(PEOPLE):
        for t in PEOPLE[i + 1:]:
            if v in (s, t):
                continue
            ps = all_shortest(s, t)
            total += sum(v in p for p in ps) / len(ps)
    return total
```

With networkx: `nx.Graph(links)`, `degree_centrality`, `closeness_centrality`, `betweenness_centrality` and `eigenvector_centrality`, and `nx.DiGraph` for directed networks.

## What the sighted picture shows

Dots joined by lines, with two triangles connected by a single line between them. Dots are often drawn larger or darker for higher centrality, so the two bridge nodes stand out.

## When it goes wrong

- **Choosing the wrong centrality.** The most-linked person is not always the best connector.
- **Disconnected networks.** Closeness needs every node reachable. Libraries then compute it within each part.
- **Large networks.** Betweenness checks all pairs of shortest paths, which is slow. Use sampled estimates.
- **Directed eigenvector centrality.** Nodes that only point outwards get zero. PageRank fixes this, see the next walkthrough.

## The most important line

```python
total += sum(v in p for p in ps) / len(ps)
```

A broker is whoever many shortest paths must pass through.

## Mental model to keep

### As a picture

A village. Degree is how many people you greet each morning. Closeness is how quickly news from you reaches everyone. Betweenness is how often you pass on messages between people who do not know each other. Eigenvector is how many of your friends are themselves well connected.

### As a rule, without a picture

Degree: links / (n - 1). Closeness: (n - 1) / total hops. Betweenness: share of shortest paths through you, over all pairs. Eigenvector: repeat "sum of neighbours", rescale.

## If you get confused, explore it by touch

Tie six buttons with string as in the example. Hold Chitra's button and feel how many strings leave it. Then cut the string between Chitra and Dev: the network falls into two pieces, showing their betweenness.

## Check yourself

1. In a network of 6 people, someone has 3 links. What is their degree centrality?
2. Someone's hops to the other 5 add up to 8. What is their closeness?
3. Why can a person with few links have a high betweenness?

### Answers

1. 0.6.
2. 0.625.
3. They may be the only bridge between two groups.

## Try next

- [PageRank, clustering coefficient and communities](05-pagerank-clustering-coefficient-and-communities.md)
