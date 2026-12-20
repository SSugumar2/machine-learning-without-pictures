# PageRank, clustering coefficient and communities

- **Category**: Recommendation and networks
- **Graphs used**: networks, given as lists of who is linked to whom.
- **Prerequisites**: [Networks and their centralities](04-networks-and-their-centralities.md)
- **Code file**: [05-pagerank-clustering-coefficient-and-communities.py](../code/10-recommendation-and-networks/05-pagerank-clustering-coefficient-and-communities.py)

## The idea in plain words

**PageRank** was invented to rank web pages. Imagine a **random walker** clicking links forever. At each step, with chance 0.85 they click a random link on the current page, and with chance 0.15 they jump to a random page anywhere. A page's PageRank is the share of time the walker spends on it. Pages linked from many important pages get more visits.

The **clustering coefficient** measures how many of a person's friends are friends with each other: how tight-knit their circle is.

**Communities** are groups of nodes with many links inside and few between. **Modularity** scores a split into communities.

## The example we will use

For PageRank, four web pages with these links:

- A links to B and C
- B links to C
- C links to A
- D links to C

Nobody links to D.

For clustering and communities, the six friends from [Networks and their centralities](04-networks-and-their-centralities.md): two triangles, Asha, Ben, Chitra and Dev, Esha, Farid, joined by Chitra and Dev.

## The equation, piece by piece

### PageRank

```
PR(p) = (1 - d) / N  +  d * sum over pages q linking to p of PR(q) / (links out of q)
```

- **d** is the damping, 0.85: the chance of following a link.
- **N** is the number of pages.

Start with every page at 1 / N and repeat until it settles.

### Clustering coefficient

```
clustering(v) = links among v's friends / possible pairs of v's friends
```

### Modularity

```
Q = sum over communities of ( links inside / all links  -  (sum of degrees inside / (2 * all links))^2 )
```

The first part is the share of links inside the community. The second is the share expected if links were made at random with the same degrees. Q above 0 means more links inside than chance.

## The derivation

Why the random walker and the formula agree:

1. If the walker is on page q, with chance d they follow one of q's links, each with chance 1 / (links out of q).
2. With chance 1 - d they jump, landing on any page with chance 1 / N.
3. In the long run, the chance of being on p is the sum of the ways to arrive there: jumping in, (1 - d) / N, plus following a link from each q that links to p.
4. That is the PageRank formula. Repeating it is like letting the walker walk.

Why the jump is needed: without it, a walker who reaches a page with no links out is stuck, and groups of pages that only link to each other would soak up all the time.

## Walkthrough with numbers

### Round 1

Every page starts at 0.25.

- C receives from A, half of 0.25; from B, all of 0.25; and from D, all of 0.25. So C = 0.15 / 4 + 0.85 times 0.625 = **0.5687**.
- A receives all of C's 0.25: **0.25**.
- B receives half of A's: **0.1437**.
- D receives nothing, only the jump: **0.0375**.

### Round 2

A: **0.5209**, B: **0.1437**, C: **0.2978**, D: **0.0375**.

The rank flows around the loop from C to A to C.

### Settled

After many rounds: A **0.373**, B **0.196**, C **0.394**, D **0.038**. They add up to **1**. networkx gives the same.

C is first, linked from three pages. A is second: only one page links to it, but that page is C, the most important. D, with no links in, only gets the jump.

### The walker

A simulated walker taking 200000 steps spends these shares of time: A **0.37**, B **0.2**, C **0.39**, D **0.04**. Very close to PageRank.

### Clustering coefficient

Chitra has 3 friends: Asha, Ben and Dev. Of the 3 possible pairs among them, only Asha and Ben are linked: **1** of 3, so **0.333**.

All six: Asha **1**, Ben **1**, Chitra **0.333**, Dev **0.333**, Esha **1**, Farid **1**. The average is **0.778**.

Chitra and Dev bridge two groups, so their friends do not know each other.

### Modularity

- **The two triangles:** **0.357**.
- **A mixed split,** {Asha, Dev, Esha} and {Ben, Chitra, Farid}: **-0.214**. Worse than chance.
- **Everyone in one group:** **0**.

The **Louvain** method, which moves nodes between groups to raise modularity, finds the two triangles: Asha, Ben, Chitra and Dev, Esha, Farid.

## The code

```python
def pagerank(rounds):
    pr = {p: 1 / 4 for p in PAGES}
    history = [pr]
    for _ in range(rounds):
        new = {}
        for p in PAGES:
            incoming = sum(pr[q] / len(OUT[q]) for q in PAGES if p in OUT[q])
            new[p] = (1 - DAMP) / 4 + DAMP * incoming
        pr = new
        history.append(pr)
    return history


def modularity(groups):
    m = len(LINKS)
    total = 0.0
    for g in groups:
        inside = sum(1 for a, b in LINKS if a in g and b in g)
        deg = sum(G.degree(p) for p in g)
        total += inside / m - (deg / (2 * m)) ** 2
    return total
```

With networkx: `nx.pagerank(G, alpha=0.85)`, `nx.clustering(G)`, `nx.average_clustering(G)`, `nx.community.modularity(G, groups)` and `nx.community.louvain_communities(G, seed=0)`.

## What the sighted picture shows

A network with dots sized by PageRank: big for important pages, tiny for pages nobody links to. For communities, the same network with each group coloured differently, showing two dense clumps joined by a single line.

## When it goes wrong

- **Link farms.** Pages linking to each other to raise their rank. Real search engines use many more signals.
- **Damping.** Higher d trusts links more and takes longer to settle.
- **Modularity's resolution limit.** In large networks it can merge small real communities.
- **Different runs of Louvain** can give different splits. Fix the seed and check stability.

## The most important line

```python
new[p] = (1 - DAMP) / 4 + DAMP * incoming
```

A page is important if important pages send their visitors to it.

## Mental model to keep

### As a picture

A tourist wandering a city of shops, walking from shop to shop along signposts, but now and then taking a taxi to a random shop. The shops where the tourist spends the most time are the ones with many signposts pointing to them from other busy shops.

### As a rule, without a picture

PageRank: (1 - d) / N plus d times the shares passed along incoming links; repeat until it settles. Clustering coefficient: links among friends over possible pairs. Modularity: share inside minus chance; above 0 is good.

## If you get confused, explore it by touch

Place four cups for the pages and 20 beads, 5 in each. Each round, move each cup's beads along its links, split equally, after setting aside 15 percent to spread evenly over all cups. After a few rounds, feel which cups are heaviest.

## Check yourself

1. A person has 3 friends, and 1 pair of them are friends. What is the clustering coefficient?
2. With 3 pages and d = 0.85, the only link into a page comes from a page with PageRank 0.5 and one link out. What is its PageRank?
3. Why does PageRank need the random jump?

### Answers

1. 0.333.
2. 0.15 / 3 + 0.85 times 0.5 = 0.475.
3. Without it, the walker gets stuck on pages with no links out or in closed loops.

## Try next

- The next category: text and topics
