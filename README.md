# Reversi Adversarial Search Program

16/12/2026

Hi, following are my overview of the Reversi adversarial search program, and answers to the open questions, for maman 02.

It is accompanied by an `Output.txt` file that shows results of several different runs.

## Overview

I decided to represent the states as instances of the Reversi object, each contains mainly a numpy matrix (this is the game board). The matrix’s coordinates are in the format `[row from top, column from left]`, each coordinate starts at 0. Even though the board is the main component of a state, it is not the only one: we have to remember whose turn it is, whether or not the last turn was a pass (two consecutive passes cause the game to terminate), and some statistics that are accumulating throughout the run. Note that the objects do not contain the history of moves that lead to this state, so there can be (theoretically) multiple move sequences that lead to the exact same state.

The Actions are simply putting a disc at a coordinate of a board, as per the rules of Reversi, OR passing (passing is considered a move and increments the turn count)

Several components together comprise the Transition Model: the current board, the current player, and the predictable order of choosing the next move, are taken into consideration by the method “getPossibleMoves” that tells which actions may be performed at each state, and by “doNextNaturalMove” that selects an action from among them according to a given/default policy. Policy has to be a function that gets a current state, a list of possible moves, and returns the move that is best according to that policy. If there is only 1 option to proceed, or the player must pass – the policy will, of course, not be considered.

Note that a “move” consists of tuple, that details both the empty tile that will be put with a new disc, and for efficiency, also the set of affected tiles as a consequence of the move. That is because to deduce that a move is legal, we have to confirm that there are directions that result in flipping the opponent’s discs. And this computation is heavy so that we’d better utilize the check process that already provides information about the move’s potential results.

The default policy for selecting the next action is as follows:

> If There are no legal Reversi moves, pass. otherwise, from among all of the empty tiles that are touched by some tile with a disc AND are a legal place to place a disc for the current player, choose the tile that was inserted earliest to the list of empty-touched tiles.

The order in which tiles are inserted to the empty-touching list, is at first, by scanning the initial state’s discs in a lowest-row-lowest-col order (row dominant), and scanning all empty tiles around each of them, in a clockwise order, starting at “10 oclock” (North West, or up-left, or offset (-1,-1) ).

This translates to checking surrounding tiles of the newly filled tile, in the following order of offsets:

```python
clockwise_coords = ((-1,-1), (-1,0), (-1,1), (0,1), (1,1), (1,0), (1,-1), (0,-1))
```

After the initial state, new empty-touching tiles are removed as needed (if they are filled), and are added in the same clockwise order, immediately after any tile has been filled with a disc.

This not only defines a fixed and predictable order, but also serves as a way to save computation, because such a list restricts the number of potential tiles that can be acted upon after each move (i could further enhance this by managing two different lists, for each player. for example i could manage the list of all tiles that are both empty and touched by an “x” disc, and these will be the candidates for moves for player “o”).

### My Heuristic function

My Heuristic function: the heuristic has 2 parts, whose weight reciprocate dynamically according to the evolving number of overall tiles occupied

the first part, which is dominant while few tiles are occupied: "the number of unique tiles that we can capture with any of our moves". More accurately: unite all tiles that can be captured by us, in any single one of our moves, into a set, and determine its size. if one move captures x tiles, and another move captures distinct y tiles, the count will benefit x + y from these two. But if one move captures x tiles, and the other captures the same tiles except from one, the count will benefit by only x + 1. This gives some indication of how many options OR powerful single moves do we have. it balances between the two rather than focusing on only one of them. Do the same for the opponent - we do not want to increase our count if it increases our opponent's even more. Then, to normalize the figure, we will first deduct our figure from the same figure of the opponent, and divide by 64. Like this we will get a value from -1 to 1.

the second part, that is dominant towards the end: number of my tiles with "my" discs. That is trivial and aligns with the metric of the end-game. To normalize, we again deduct the opponent's figure from ours, and again divide by 64.

To dynamically balance between the two features, we will assign complementing weights (that sum to exactly 1) to the features based on the number of empty tiles remaining. Like that, we also align perfectly with the end-game goal: the only thing that matters then is the disc count (we also put an explicit condition for when the game ends, so that any number of discs greater than the opponent’s is a full 1 heuristic (tie is 0).

### Examples for calculating my heuristic function

#### Example 1

we will calculate the heuristic value for “o”:

first part is the number of tiles that could be involved in any possible placement of “o” (and its propagation). This is the count of the blue circles drawn next:

i.e: 6.

for the opposite player, x, the figure consists of empty tiles [5,3] and [6,4], and the one containing “o”: [4,3]. in sum: 3.

in sum we have 6 - 3 = 3 for “capturable Tiles”

second part is the difference between the number of discs:

that is simply 1 – 6 = -5 for “existing Discs”.

now for the final calculation, we assign weights for each of the features, based on the general number of full tiles:

```text
result = (57/64 * “capturableTiles” + 7/64 * “existingDiscs”) / (64) = (2.67 – 0.55) / 64 = 0.033.
```

So the heuristic predicts a slight advantage to “o”

#### Example 2

Suppose it is x’s turn. That is clearly a symmetric state.

first part is the number of tiles that could be involved in any possible placement of x (and its propagation). That is: all of the tiles from [1,2] to [5,2] (the empty tiles that can be put with an x) and the 3 “o” tiles that may be captured by x’s. in sum: 8. the same figure from the perspective of “o” is clearly the same. thus, we get: feature capturableTiles is 8 – 8 = 0.

similarly, the number of existing discs is clearly identical so existingDiscs is also 0, so the weights do not matter.

And we get a heuristic value of 0 after all – equal chances for winning and losing.

Note that in any situation (except when the game ends), the heuristic value of “x” is exactly (1 – h(“o”)), and vice versa. This happens because both of the features are calculated as a difference between the corresponding metrics of each player.

### Other strategies, or “features”

other strategies, or “features”, that a heuristic can take into consideration, are:

1. Number of corners occupied – corners are strong because they cannot be re-taken once captured – important in the beginning/mid game.
2. Number of available moves – might help us sustain the freedom to choose the most prolific next move, and also prevent us from having to pass our turn.
3. something like the “average tiles that can be captured from any of my k highest capturing moves” – this focuses on the potential to change the balance of discs in a few turns, while taking into account that my best move might get blocked by a subsequent opponent’s move (thus we consider multiple options (k) instead of only the best one) – this, in my opinion, is relevant just as “my discs count” until almost the very end.

we can combine these features, along with the features that we already implemented, with varying dynamic weights (according to the stage of the game for instance), and achieve more prolific heuristics. Though, we must to consider the complexity of computations so that we do not resort to reducing our turns-horizon: that can be detrimental for the heuristic’s performance.

## Answers to open questions

### 1c

Yes, the results of running “Reversi.py –displayAllActions num”, are always the same. that is because there is no random / undefined component involved in selecting moves: we always select the oldest “empty-touching-tile” that was inserted to the list, which in its turn (the list) is built according to a defined clockwise order around the tile that is filled on each move.

### 2a

Yes, the results are again consistent, and because of similar reasons: the heuristic function chooses the first best-evaluated move, and since the overall moves are still presented in a fixed order as before, the result is predictable.

### 2b

To compare to different heuristics, we can run multiple scenarios (maybe while introducing a random component such as when the heuristic has multiple best options) where 1 player plays by heuristic x, and the other plays by heuristic y, and prefer the one that wins most often. We may also perform a mathematical analysis and discover that one heuristic is strictly tighter and more accurate than the other. We can also compare each heuristic to other heuristics across multiple scenarios, and decide whether x or y is more competitive.

### 3c

As I explained before, my heuristic actually adapts to the stage of the game: it gives reciprocating weights to two features, that are evolving with total disc-count on the board. Even though, the optimal weighting might not be linear as I did, and could involve more features. A major flaw of my heuristic is that it does not abstain from moves that can result in the opponent eliminating all of our discs from the board.

### 3a

The time complexity of the game when running a 2-horizon minimax for both players, is: (branching factor = b = 10, Board_dim = d = 8): At worst case scenario, players will fill the board, so we d * d turns (excluding passes). On each turn, a player tests for O(b^horizon) = O(b^2) possible states, running the heuristic on each of them. so that if the complexity of the heuristic is O(h), the total complexity will be: O((b*d)^2) * O(h)

### 3b

If the horizon of the minimax algorithm would be unlimited, we would perform O(b^(d^2)) heuristic evaluations for the leaves, but with each turn, the maximal depth would decrease by approximately 1 (the issue of passes is not addressed – they do not advance the game). In general, that would result in b^(d^2) + b^(d^2 -1) + ... + b, evaluations of states with the heuristic function, and sum up to O(b^(d^2))

### 3c

In order to enable best pruning (if applying alpha beta algorithm for example), assuming horizon of 2, the most successful strategy would first reveal the leaves of the min-max tree that have the best heuristic values from the max-player’s perspective. Like this, the first node at the middle level (where the min player decides) would get a very high value right from the start (This requires checking b ^ 2 states). Afterwards, every subsequent branch from among the b -1 branches at the middle level (where min decides), will conclude, after checking only one leaf, that the min-player can select a lower value leaf node, and so all the other leaves in that sub-tree (b – 1) are irrelevant – even if they are better, the min player will never opt for them. In summary – if we find a way to sort the states that can be reached in exactly 2 turns, in descending order, based on their heuristic value (from the max-player’s perspective), we should only have to check b^2 states, and then only b – 1 more. A way to do this can be sorting the next (distance = 1) moves from the best to worst according to max-player’s heuristic value, and only then check each of their subsequent (distance = 2) leaves. That is because our heuristic generally increases utility, so that it is more likely that branches of high heuristic valued-states will lead to the best high heuristic valued-states at distance=2.
